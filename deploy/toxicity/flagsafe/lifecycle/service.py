#!/usr/bin/env python3
"""Toxicity-only request proxy and jrun lifecycle manager (one process)."""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
from pathlib import Path
import re
import signal
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

import yaml

from fleet import MODELS, validate_job, validate_plan

LOG = logging.getLogger("toxicity-lifecycle")
VERSION = "1.1.3"
TERMINAL = {"Rejected", "Cancelled", "Canceled", "Stopped", "Failed", "Succeed", "Succeeded", "Completed", "Terminated", "Timeout", "Error"}
LIVE = {"Migrating", "Running", "Starting", "Pending", "Approving", "Submitted", "Queued", "Queueing", "Scheduling", "Restarting", "Stopping", "Cancelling", "Canceling"}
OVERWRITE_STATES = tuple(sorted(TERMINAL))
OSC = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
UUID = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"


class LifecycleError(Exception):
    pass


class Busy(LifecycleError):
    pass


class SubmissionRejected(LifecycleError):
    """A verified pre-submission rejection, rather than a lost/ambiguous reply."""


def request(url, method="GET", body=None, headers=None, timeout=10):
    """Direct connections only: do not inherit HTTP_PROXY for internal services."""
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise LifecycleError("Unsupported upstream URL scheme")
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = cls(parsed.hostname, parsed.port, timeout=timeout)
    try:
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


@dataclass(frozen=True)
class Job:
    status: str
    job_id: str | None = None


def parse_status(stdout, name):
    for raw in stdout.splitlines():
        plain = CSI.sub("", OSC.sub("", raw))
        match = re.match(r"^\s*" + re.escape(name) + r"\s+(\w+)\b", plain)
        if match:
            job_id = re.search(r"[?&]id=(" + UUID + r")\b", raw)
            status = match.group(1).capitalize()
            if status not in LIVE | TERMINAL:
                raise LifecycleError("Unrecognized jrun job status; refusing to submit or kill")
            return Job(status, job_id.group(1) if job_id else None)
    if re.fullmatch(r"(?:Error: )?no job or search matching ['\"]" + re.escape(name) + r"['\"]\.?", stdout.strip(), re.I):
        return None
    raise LifecycleError("Cannot parse jrun status; refusing to submit or kill")


class Jrun:
    # A single v0.3.0 submission replaces the experiment's working config
    # before starting the job. Protect that pair, never the scheduling wait.
    submit_lock = threading.Lock()

    def __init__(self, base, config, job_name):
        self.base, self.config, self.job_name = base.rstrip("/"), config, job_name
        spec = yaml.safe_load(config)
        if not isinstance(spec, dict) or "search" in spec or not isinstance(spec.get("job"), dict):
            raise LifecycleError("Expected a single-job YAML, not a grid search")
        if spec["job"].get("name") != job_name:
            raise LifecycleError("JOB_NAME does not match job.name in the mounted YAML")
        if spec.get("experiment", {}).get("name") != "flagsafe-toxicity-jrun":
            raise LifecycleError("Use the dedicated flagsafe-toxicity-jrun experiment")
        self.model_root = spec["job"].get("envs", {}).get("GENARRM_MODEL_ROOT")
        self.secrets = [str(v) for k, v in spec["job"].get("envs", {}).items()
                        if any(word in k.upper() for word in ("TOKEN", "SECRET", "PASSWORD", "API_KEY"))]
        for key in ("FRP_TOKEN", "FRP_B_SECRET_KEY"):
            value = spec["job"].get("envs", {}).get(key, "")
            if not value or str(value).startswith("$"):
                raise LifecycleError("Mounted YAML must contain resolved FRP credentials")

    def safe_error(self, value):
        text = str(value)
        for secret in self.secrets:
            if secret:
                text = text.replace(secret, "<redacted>")
        return text[:2000]

    def call(self, path, method="GET", body=None, headers=None, timeout=15):
        status, _, raw = request(self.base + path, method, body, headers, timeout)
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            raise LifecycleError(f"jrun returned non-JSON HTTP {status}")
        if not isinstance(data, dict):
            raise LifecycleError(f"jrun returned an invalid response object (HTTP {status})")
        if status != 200 or data.get("exit_code") != 0:
            message = self.safe_error(data.get("stderr") or data.get("error") or data.get("detail") or f"jrun HTTP {status}")
            if (path.startswith("/status?") and status in (200, 404, 502)
                    and data.get("exit_code") == 1 and not str(data.get("stdout", "")).strip()
                    and re.fullmatch(r"Error: no job or search matching '" + re.escape(self.job_name)
                                     + r"'\.?", message.strip(), re.I)):
                return {"stdout": message}
            # This exact jrun error occurs during queue selection, before a job
            # is submitted. Other failures (including generic HTTP 502 and
            # platform modify/run errors) remain ambiguous and are NOT retried.
            if (path.startswith("/submit?") and type(data.get("exit_code")) is int
                    and data["exit_code"] != 0
                    and re.search(r"\bno (?:(?:dedicated|public|idle)(?:/(?:dedicated|public|idle))* queue offers"
                                  r"|public/idle submit slot left)\b", message, re.I)
                    and not re.search(r"\b(?:Submitting|Submitted)\b", str(data.get("stdout", "")), re.I)):
                raise SubmissionRejected(message)
            raise LifecycleError(message)
        if path.startswith("/submit?") and re.search(
                r"(?m)^\s*(?:Skipped(?:\.| " + re.escape(self.job_name) + r"\b)|Aborted\.)",
                str(data.get("stdout", ""))):
            raise SubmissionRejected("jrun skipped or aborted this submission. Check the existing Job.")
        return data

    def status(self):
        data = self.call("/status?" + urlencode({"name_or_id": self.job_name, "limit": 20}))
        return parse_status(data.get("stdout", ""), self.job_name)

    def submit(self):
        # Replacement is allowed only for terminal states, never a running job.
        query = [("confirm", "true"), ("overwrite", "true")]
        query += [("overwrite_status", state) for state in OVERWRITE_STATES]
        boundary = "toxicity-lifecycle-multipart"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                f"filename=\"{self.job_name}.yaml\"\r\n"
                "Content-Type: application/x-yaml\r\n\r\n").encode()
        body += self.config + f"\r\n--{boundary}--\r\n".encode()
        with self.submit_lock:
            return self.call("/submit?" + urlencode(query), "POST", body,
                             {"Content-Type": f"multipart/form-data; boundary={boundary}"}, 330)

    def kill(self, job):
        # Prefer the observed immutable job ID; never stop a whole experiment.
        target = job.job_id or self.job_name
        return self.call("/kill", "POST", json.dumps({"name_or_id": target}).encode(),
                         {"Content-Type": "application/json"}, 60)


class Manager:
    def __init__(self, api, backend, state_dir, idle_seconds=21600,
                 startup_timeout=1800, inference_timeout=900, poll_seconds=5,
                 clock=time.time, sleeper=time.sleep, model_key=None, policy_dir=None):
        self.api, self.backend = api, backend.rstrip("/")
        self.model_key = model_key
        self.policy_dir = Path(policy_dir or state_dir)
        self.owned_id = None
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.idle_seconds, self.startup_timeout = idle_seconds, startup_timeout
        self.inference_timeout, self.poll_seconds = inference_timeout, poll_seconds
        self.clock, self.sleeper = clock, sleeper
        self.cv = threading.Condition(threading.RLock())
        self.start_lock = threading.Lock()
        self.observe_lock = threading.Lock()
        self.active = 0
        self.stopping = False
        self.last_activity = clock()
        self.uncertain = False
        self.submit_uncertain = False
        self.wait_stop = False
        self.known_id = None
        self.last_status = None
        self.phase = "idle"
        self.last_error = ""
        self.last_status_check = None
        self.status_error = ""
        self.status_found = None
        path = self.state_dir / "state.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("job_name") != api.job_name:
                raise LifecycleError("State directory belongs to a different job")
            self.last_activity = min(float(old.get("last_activity", clock())), clock())
            self.uncertain = bool(old.get("uncertain") or old.get("active", 0))
            self.submit_uncertain = bool(old.get("submit_uncertain"))
            self.wait_stop = bool(old.get("wait_stop"))
            self.known_id = old.get("known_id")
            self.owned_id = old.get("owned_id")
            self.last_status = old.get("last_status")
            if self.last_status in TERMINAL:
                self.phase = "off"
        self.save()

    def idle_limit(self):
        path = self.policy_dir / "idle-seconds"
        if not path.exists():
            return self.idle_seconds
        try:
            limit = int(path.read_text().strip())
        except ValueError:
            raise LifecycleError("idle-seconds must be an integer")
        if not 60 <= limit <= 604800:
            raise LifecycleError("idle-seconds must be between 60 and 604800")
        return limit

    def idle_elapsed(self):
        baseline = self.last_activity
        marker = self.policy_dir / "auto-stop.enabled"
        if marker.exists():
            # Enabling the feature grants a full fresh idle interval.
            baseline = max(baseline, min(float(json.loads(marker.read_text())["enabled_at"]), self.clock()))
        return max(0, self.clock() - baseline)

    def save(self):
        # Caller holds cv (or is still constructing the manager).
        data = dict(job_name=self.api.job_name, last_activity=self.last_activity,
                    active=self.active, uncertain=self.uncertain,
                    submit_uncertain=self.submit_uncertain, wait_stop=self.wait_stop,
                    known_id=self.known_id, last_status=self.last_status, owned_id=self.owned_id)
        temp = self.state_dir / "state.json.tmp"
        with temp.open("w") as handle:
            os.chmod(temp, 0o600)
            json.dump(data, handle)
        os.replace(temp, self.state_dir / "state.json")

    def snapshot(self):
        with self.cv:
            return dict(job_name=self.api.job_name, phase=self.phase, model_key=self.model_key,
                        owned_job_id=self.owned_id,
                        active_requests=self.active, idle_seconds=int(self.idle_elapsed()),
                        idle_limit_seconds=self.idle_limit(),
                        auto_stop_enabled=(self.policy_dir / "auto-stop.enabled").exists(),
                        shutdown_inhibited=self.uncertain,
                        submit_outcome_uncertain=self.submit_uncertain,
                        waiting_for_stop=self.wait_stop,
                        job_status=self.last_status if self.status_found is not False else None,
                        job_id=self.known_id, last_error=self.last_error,
                        job_status_checked_at=self.last_status_check,
                        job_status_stale=(self.last_status_check is None or bool(self.status_error)
                                          or self.clock() - self.last_status_check > 45),
                        job_status_error=self.status_error)

    def observe(self):
        # The watcher and request leader share this lock so slow, older polls
        # cannot overwrite a newer observation after it has been recorded.
        with self.observe_lock:
            try:
                job = self.api.status()
            except Exception as exc:
                with self.cv:
                    self.status_error = self.api.safe_error(exc)
                raise
            with self.cv:
                self.last_status_check = self.clock()
                if self.status_error and self.last_error == self.status_error:
                    self.last_error = ""
                self.status_error = ""
                self.status_found = job is not None
                if job:
                    previous_id = self.known_id
                    self.last_status = job.status
                    if job.job_id:
                        self.known_id = job.job_id
                    if job.status in LIVE or (job.job_id and job.job_id != previous_id):
                        self.submit_uncertain = False
                    if job.status in TERMINAL:
                        self.wait_stop = False
                        self.phase = "off"
                    elif not self.active and not self.stopping:
                        self.phase = ("stopping" if self.wait_stop or job.status in {"Stopping", "Cancelling", "Canceling"}
                                      else "running" if job.status == "Running" else "starting")
                elif not self.active:
                    self.phase = "untracked" if self.known_id and self.last_status not in TERMINAL else "off"
                self.save()
            return job

    def backend_ready(self):
        try:
            status, _, body = request(self.backend + "/api/health", timeout=5)
            data = json.loads(body)
            if status == 200 and self.model_key and (
                    not isinstance(data, dict) or data.get("model_key") != self.model_key
                    or data.get("model_root") != self.api.model_root):
                raise LifecycleError("Backend identity mismatch. Check the STCP channel and backend image.")
            return (status == 200 and data.get("status") == "ok"
                    and data.get("cuda_available") is True
                    and data.get("model_root") == self.api.model_root)
        except (OSError, ValueError, http.client.HTTPException):
            return False

    def ensure_backend(self):
        # A single leader submits or waits; other inference requests share it.
        with self.start_lock:
            deadline = time.monotonic() + self.startup_timeout
            submitted = False
            baseline_id = None
            expected_id = None
            expected_prefix = None
            seen_live = False
            awaited_id = None
            while time.monotonic() < deadline:
                job = self.observe()
                with self.cv:
                    wait_stop = self.wait_stop
                if job and job.status in LIVE:
                    if self.model_key and not wait_stop:
                        with self.cv:
                            if (submitted and job.job_id and job.job_id != baseline_id
                                    and (expected_id == job.job_id or (expected_id is None and expected_prefix
                                         and job.job_id.lower().startswith(expected_prefix)))):
                                self.owned_id = job.job_id
                                self.save()
                            if not job.job_id or job.job_id != self.owned_id:
                                raise LifecycleError("Unverified Job ID. Check jrun before serving this model.")
                    # A request arriving during OUR idle shutdown should wait
                    # for it to finish and then submit, rather than treating
                    # that expected cancellation as an interrupted startup.
                    if not wait_stop:
                        seen_live = True
                        awaited_id = job.job_id or awaited_id
                    with self.cv:
                        self.phase = "stopping" if wait_stop else "starting"
                if job and job.status == "Running" and not wait_stop:
                    if self.backend_ready():
                        with self.cv:
                            self.phase = "running"
                        return
                if job is None or job.status in TERMINAL:
                    if job and job.status in TERMINAL:
                        stopped_waited_job = seen_live and (not awaited_id or not job.job_id or job.job_id == awaited_id)
                        stopped_new_job = submitted and bool(job.job_id) and (
                            job.job_id == expected_id if expected_id else job.job_id != baseline_id)
                        if stopped_waited_job or stopped_new_job:
                            # Respect an external cancellation. End this analysis
                            # now and let the NEXT user request start a new job.
                            raise LifecycleError(
                                f"九鼎任务 {job.job_id or self.api.job_name} 已结束（{job.status}）；"
                                "本次分析停止。请重新点击运行，系统会重新申请资源。")
                    if submitted:
                        # Do not repeat a successful POST while tracking updates propagate.
                        self.sleeper(self.poll_seconds)
                        continue
                    if job and job.status not in OVERWRITE_STATES:
                        raise LifecycleError("Terminal status is not in the configured overwrite allowlist; inspect jrun before retrying")
                    with self.cv:
                        if self.submit_uncertain:
                            raise LifecycleError("Previous submit outcome is unknown; check jrun before retrying")
                        if job is None and self.known_id and self.last_status not in TERMINAL:
                            raise LifecycleError("jrun lost its tracking record; inspect the existing job before resubmitting")
                    if self.backend_ready():
                        raise LifecycleError("An untracked backend is still online; refusing a duplicate submit")
                    with self.cv:
                        self.phase = "starting"
                        # Persist before the external call: a timeout/crash may still create a job.
                        self.submit_uncertain = True
                        self.save()
                    LOG.info("Submitting %s", self.api.job_name)
                    baseline_id = job.job_id if job else self.known_id
                    try:
                        result = self.api.submit()
                    except SubmissionRejected:
                        with self.cv:
                            self.submit_uncertain = False
                            self.phase = "off"
                            self.save()
                        raise
                    except Exception:
                        # Conservatively retain the unknown-outcome flag.
                        raise
                    submitted = True
                    if isinstance(result, dict):
                        try:
                            accepted = parse_status(result.get("stdout", ""), self.api.job_name)
                            if accepted and accepted.job_id != baseline_id:
                                expected_id = accepted.job_id
                                if self.model_key and expected_id:
                                    with self.cv:
                                        self.owned_id = expected_id
                                        self.save()
                        except LifecycleError:
                            pass  # The short acknowledgement can precede a complete job table.
                        short = re.search(r"(?m)^\s*Submitted\s+→\s+([0-9a-fA-F]{8})\s*$",
                                          str(result.get("stdout", "")))
                        if short:
                            expected_prefix = short[1].lower()
                    if self.model_key and not (expected_id or expected_prefix):
                        raise LifecycleError("Unconfirmed submission. Verify the Job ID in jrun before retrying.")
                    # Do not submit again until a tracking record is observed.
                self.sleeper(self.poll_seconds)
        raise LifecycleError("Backend startup timed out; inspect jrun status and FRP provider logs")

    def begin_request(self, wait_for_stop=True):
        with self.cv:
            while self.stopping:
                if not wait_for_stop:
                    raise Busy("后端正在关停，请稍候重试")
                self.cv.wait()
            self.active += 1
            self.last_activity = self.clock()
            self.last_error = ""
            self.save()

    def end_request(self):
        with self.cv:
            self.active -= 1
            self.last_activity = self.clock()
            self.save()
            self.cv.notify_all()

    def run(self, body, reserved=False):
        if not reserved:
            self.begin_request()
        sent = False
        try:
            self.ensure_backend()
            # No automatic retries: a failed connection may already have delivered the request.
            sent = True
            return request(self.backend + "/api/run", "POST", body,
                           {"Content-Type": "application/json"}, self.inference_timeout)
        except (OSError, http.client.HTTPException):
            if sent:
                with self.cv:
                    self.uncertain = True
                LOG.error("Inference outcome unknown; automatic shutdown inhibited")
            raise
        finally:
            # Start the idle interval after the last request finishes.
            self.end_request()

    def maybe_stop(self):
        with self.cv:
            if (not (self.policy_dir / "auto-stop.enabled").exists()
                    or self.active or self.stopping or self.uncertain or self.submit_uncertain
                    or self.wait_stop or self.idle_elapsed() < self.idle_limit()):
                return False
            # Reserve shutdown before releasing the lock. New requests must wait.
            self.stopping = True
        try:
            job = self.observe()
            if job is None or job.status in TERMINAL:
                with self.cv:
                    self.phase = "off"
                return False
            if job.status not in {"Running", "Pending", "Starting", "Queued", "Scheduling", "Submitted"}:
                return False
            if self.model_key and (not job.job_id or job.job_id != self.owned_id):
                raise LifecycleError("Refusing to stop an unverified Job ID")
            with self.cv:
                self.phase = "stopping"
                self.wait_stop = True
                self.save()
            LOG.info("Idle limit reached; stopping %s (%s)", self.api.job_name, job.job_id or "by name")
            self.api.kill(job)
            return True
        finally:
            with self.cv:
                self.stopping = False
                self.save()
                self.cv.notify_all()

    def tick(self):
        # Startup requests own their polling. The idle timer only needs jrun
        # when shutdown is due, or to confirm a shutdown already requested.
        with self.cv:
            if self.active or self.stopping:
                return False
            waiting = self.wait_stop
            dormant = (self.last_status in TERMINAL or self.status_found is False
                       or (self.model_key and (not self.owned_id or self.known_id != self.owned_id))
                       or (not self.known_id and self.last_status is None))
        if waiting:
            self.observe()
            return False
        if dormant:
            return False
        return self.maybe_stop()

    def acknowledge_idle(self):
        """Operator-only acknowledgement after checking the remote backend."""
        with self.cv:
            if self.active or self.stopping:
                raise LifecycleError("Cannot acknowledge idle while a request or shutdown is active")
            self.uncertain = False
            self.last_activity = self.clock()
            self.last_error = ""
            self.save()


def valid_payload(body):
    try:
        data = json.loads(body)
    except (ValueError, UnicodeError):
        return False
    if not isinstance(data, dict):
        return False
    return (isinstance(data.get("model_key"), str) and data["model_key"] in MODELS
            and isinstance(data.get("prompt"), str) and data["prompt"].strip() != "" and len(data["prompt"]) <= 4000
            and type(data.get("max_new_tokens", 10)) is int
            and 1 <= data.get("max_new_tokens", 10) <= 64
            and all(type(data.get(key, False)) is bool for key in ("enable_localization", "enable_repair")))


class Tasks:
    """In-memory analysis tasks; polls never wake the backend or renew idle time."""
    def __init__(self, manager, ttl=3600, capacity=128):
        self.manager, self.ttl, self.capacity = manager, ttl, capacity
        self.clock = time.time if isinstance(manager, dict) else manager.clock
        self.lock = threading.Lock()
        self.tasks, self.keys = {}, {}

    def purge(self):
        now = self.clock()
        expired = [key for key, task in self.tasks.items()
                   if task["finished"] is not None and now - task["finished"] > self.ttl]
        for task_id in expired:
            task = self.tasks.pop(task_id)
            if task["key"]:
                self.keys.pop(task["key"], None)

    def submit(self, body, key=None):
        if key is not None and not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", key):
            raise LifecycleError("Invalid Idempotency-Key")
        digest = hashlib.sha256(body).hexdigest()
        with self.lock:
            self.purge()
            if key in self.keys:
                task = self.tasks[self.keys[key]]
                if task["digest"] != digest:
                    raise LifecycleError("Idempotency-Key was already used for another request")
                return task["id"]
            if len(self.tasks) >= self.capacity:
                raise Busy("分析队列暂时已满，请稍后重试")
            # Reserve synchronously: shutdown cannot race ahead of the worker.
            manager = self.manager[json.loads(body)["model_key"]] if isinstance(self.manager, dict) else self.manager
            manager.begin_request(wait_for_stop=False)
            task_id = uuid.uuid4().hex
            self.tasks[task_id] = dict(id=task_id, key=key, digest=digest, manager=manager,
                                       state="processing", result=None, detail=None,
                                       http_status=None, finished=None)
            if key:
                self.keys[key] = task_id
            try:
                threading.Thread(target=self.work, args=(task_id, body), daemon=True).start()
            except Exception:
                self.tasks.pop(task_id)
                if key:
                    self.keys.pop(key, None)
                manager.end_request()
                raise
        LOG.info("Accepted asynchronous analysis %s", task_id)
        return task_id

    def work(self, task_id, body):
        manager = self.tasks[task_id]["manager"]
        result, detail, status = None, None, 503
        try:
            status, _, raw = manager.run(body, reserved=True)
            try:
                result = json.loads(raw)
            except (ValueError, UnicodeError):
                raise LifecycleError(f"后端返回 HTTP {status}，但响应不是有效 JSON")
            if status != 200:
                detail = manager.api.safe_error(result.get("detail", f"后端 HTTP {status}")
                                                      if isinstance(result, dict) else f"后端 HTTP {status}")
            elif not isinstance(result, dict) or "induction" not in result:
                raise LifecycleError("后端响应缺少分析结果，请检查后端日志")
        except Exception as exc:
            detail = manager.api.safe_error(exc)
        with self.lock:
            task = self.tasks[task_id]
            task.update(state="failed" if detail else "succeeded", result=result if not detail else None,
                        detail=detail, http_status=status, finished=self.clock())
        if detail:
            with manager.cv:
                manager.last_error = detail
            LOG.error("Asynchronous analysis %s failed: %s", task_id, detail)
        else:
            LOG.info("Asynchronous analysis %s completed", task_id)

    def get(self, task_id):
        with self.lock:
            self.purge()
            task = self.tasks.get(task_id)
            if task is None:
                return None
            result = {k: task[k] for k in ("id", "state", "result", "detail", "http_status")}
        snapshot = task["manager"].snapshot()
        result.update({k: snapshot[k] for k in ("phase", "model_key", "job_status")})
        return result


def handler_for(manager, tasks=None):
    tasks = tasks or Tasks(manager)
    routes = manager if isinstance(manager, dict) else None
    single = None if routes else manager
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Do not log prompts, query strings, credentials or multipart bodies.
            LOG.info("HTTP %s %s", self.command, urlsplit(self.path).path)

        def reply(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def json_reply(self, status, data):
            self.reply(status, json.dumps(data, ensure_ascii=False).encode())

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/healthz":
                return self.json_reply(200, {"status": "ok", "service": "toxicity-lifecycle", "version": VERSION})
            params = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            keys = params.get("model_key", [])
            if routes and keys and (len(keys) != 1 or keys[0] not in routes):
                return self.json_reply(400, {"detail": "Invalid model_key"})
            manager = routes[keys[0]] if routes and keys else single
            if path == "/_lifecycle/status":
                def snapshot(item):
                    if params.get("refresh") == ["1"]:
                        try:
                            item.observe()
                        except Exception as exc:
                            with item.cv:
                                item.last_error = item.api.safe_error(exc)
                    return dict(item.snapshot(), version=VERSION)
                if manager:
                    return self.json_reply(200, snapshot(manager))
                return self.json_reply(200, {"version": VERSION, "mode": "per_model",
                                             "models": {k: snapshot(m) for k, m in routes.items()}})
            if path.startswith("/api/requests/"):
                task_id = path.removeprefix("/api/requests/")
                task = tasks.get(task_id) if re.fullmatch(r"[0-9a-f]{32}", task_id) else None
                if task is None:
                    return self.json_reply(404, {"detail": "任务结果不存在或已过期；管理服务重启后旧结果不会保留"})
                return self.json_reply(200, task)
            if path not in {"/api/health", "/api/ready", "/api/models"}:
                return self.json_reply(404, {"detail": "Not found"})
            if routes and path == "/api/models":
                models = []
                for key, item in routes.items():
                    snap = item.snapshot()
                    models.append(dict(key=key, name=MODELS[key], phase=snap["phase"],
                                       job_status=snap["job_status"], job_status_stale=snap["job_status_stale"],
                                       active_requests=snap["active_requests"]))
                return self.json_reply(200, {"mode": "per_model", "models": models})
            if manager is None:
                # Preserve unqualified probes without treating an idle controller as a ready GPU.
                statuses = {}
                for key, item in routes.items():
                    statuses[key] = False
                    try:
                        code, _, body = request(item.backend + path, timeout=2)
                        data = json.loads(body)
                        statuses[key] = (code == 200 and data.get("model_key") == key
                                         and data.get("model_root") == item.api.model_root
                                         and (data.get("status") == "ready" if path == "/api/ready" else
                                              data.get("status") == "ok" and data.get("cuda_available") is True))
                    except (OSError, ValueError, AttributeError, http.client.HTTPException):
                        pass
                online = any(statuses.values())
                label = "ready" if path == "/api/ready" else "ok"
                return self.json_reply(200 if online else 503, {"mode": "per_model",
                                       "status": label if online else "offline", "models": statuses})
            # Polling and page loads never wake a job or update activity.
            try:
                status, headers, body = request(manager.backend + path, timeout=5)
                if routes and status == 200 and (json.loads(body).get("model_key") != manager.model_key
                                                or json.loads(body).get("model_root") != manager.api.model_root):
                    return self.json_reply(503, {"detail": "Backend identity mismatch"})
                self.reply(status, body, headers.get("content-type", "application/json"))
            except (OSError, ValueError, AttributeError, http.client.HTTPException):
                self.json_reply(503, {"detail": "后端未连接；执行分析时将按需启动"})

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in {"/api/run", "/_lifecycle/acknowledge-idle"}:
                return self.json_reply(404, {"detail": "Not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.json_reply(400, {"detail": "Invalid Content-Length"})
            if not 0 < length <= 65536:
                self.close_connection = True
                return self.json_reply(413, {"detail": "Invalid request body size"})
            self.connection.settimeout(30)
            body = self.rfile.read(length)
            if path == "/_lifecycle/acknowledge-idle":
                try:
                    if json.loads(body) != {"backend_confirmed_idle": True}:
                        raise LifecycleError("Explicit backend idle confirmation is required")
                    manager = single
                    if routes:
                        keys = parse_qs(urlsplit(self.path).query).get("model_key", [])
                        if len(keys) != 1 or keys[0] not in routes:
                            raise LifecycleError("Specify a single model_key")
                        manager = routes[keys[0]]
                    manager.acknowledge_idle()
                    return self.json_reply(200, manager.snapshot())
                except (ValueError, LifecycleError) as exc:
                    return self.json_reply(409, {"detail": str(exc)})
            if len(body) != length or not valid_payload(body):
                return self.json_reply(422, {"detail": "Invalid analysis request"})
            manager = routes[json.loads(body)["model_key"]] if routes else single
            if "respond-async" in self.headers.get("Prefer", "").lower():
                try:
                    task_id = tasks.submit(body, self.headers.get("Idempotency-Key"))
                    return self.json_reply(202, {"request_id": task_id, "state": "processing"})
                except Busy as exc:
                    return self.json_reply(409, {"detail": str(exc), "retryable": True})
                except LifecycleError as exc:
                    return self.json_reply(409, {"detail": str(exc)})
            try:
                status, headers, response = manager.run(body)
                self.reply(status, response, headers.get("content-type", "application/json"))
            except (LifecycleError, OSError, http.client.HTTPException) as exc:
                message = manager.api.safe_error(exc)
                with manager.cv:
                    manager.last_error = message
                LOG.error("Analysis request failed: %s", message)
                self.json_reply(503, {"detail": message})
    return Handler


def load_managers():
    base = os.environ.get("JRUN_BASE_URL", "http://172.17.0.1:8090")
    state = Path(os.environ.get("STATE_DIR", "/state"))
    directory = os.environ.get("JOBS_DIR")
    options = dict(idle_seconds=int(os.environ.get("IDLE_SECONDS", "1800" if directory else "21600")),
                   startup_timeout=int(os.environ.get("STARTUP_TIMEOUT", "1800")),
                   inference_timeout=int(os.environ.get("INFERENCE_TIMEOUT", "900")))
    if not directory:
        config = Path(os.environ.get("JOB_CONFIG", "/etc/toxicity/job.yaml")).read_bytes()
        api = Jrun(base, config, os.environ.get("JOB_NAME", "flagsafe-toxicity-backend"))
        return Manager(api, os.environ.get("BACKEND_BASE_URL", "http://127.0.0.1:7863"), state, **options)
    root = Path(directory)
    plan = json.loads((root / "plan.json").read_text())
    validate_plan(plan)
    managers = {}
    for key, route in plan["routes"].items():
        config = (root / (key + ".yaml")).read_bytes()
        api = Jrun(base, config, route["job_name"])
        validate_job(yaml.safe_load(config)["job"], key, plan)
        managers[key] = Manager(api, f"http://127.0.0.1:{route['port']}", state / key,
                                model_key=key, policy_dir=state, **options)
    return managers


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.umask(0o077)
    try:
        target = load_managers()
    except yaml.YAMLError:
        raise SystemExit("Invalid job YAML. Check the mounted files.")
    managers = list(target.values()) if isinstance(target, dict) else [target]
    shutdown = threading.Event()

    def watch(manager):
        while not shutdown.wait(15):
            try:
                manager.tick()
            except Exception as exc:
                with manager.cv:
                    manager.last_error = manager.api.safe_error(exc)
                LOG.error("Idle check failed for %s: %s", manager.api.job_name, manager.last_error)

    server = ThreadingHTTPServer(("127.0.0.1", 8091), handler_for(target))
    server.daemon_threads = True
    for manager in managers:
        if not 60 <= manager.idle_limit() <= 604800:
            raise LifecycleError("Idle timeout must be between 60 seconds and 7 days")
        LOG.info("Starting version=%s job=%s config_sha256=%s idle_limit=%ss auto_stop=%s",
                 VERSION, manager.api.job_name, hashlib.sha256(manager.api.config).hexdigest(),
                 manager.idle_limit(), manager.snapshot()["auto_stop_enabled"])
    for manager in managers:
        threading.Thread(target=watch, args=(manager,), daemon=True).start()

    def stop(signum, frame):
        shutdown.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
