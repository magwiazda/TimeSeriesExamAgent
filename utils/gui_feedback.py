"""
GUI module for user feedback input during exam generation.
Replaces console input with a more user-friendly graphical interface.
Uses a long-lived server so the same browser tab is reused for all feedback requests.
"""

import logging
import os
import threading
import http.server
import socketserver
import webbrowser
import urllib.parse
import html
import time
import platform
import subprocess

from utils.autonomous_generation.logger_wrapper import LoggerWrapper

# Port for the local feedback HTTP server
GUI_FEEDBACK_PORT = 3000

# Session state for long-lived server (shared across feedback requests)
_session_lock = threading.Lock()
_session = {
    "exam_content": "",
    "title": "Exam Feedback",
    "ready": False,
    "result_container": {"value": None},
    "result_event": None,
    "log": None,
}
_server_thread = None
_httpd = None
_browser_opened = False


def get_user_feedback_gui(exam_content: str, title: str = "Exam Feedback", logger: LoggerWrapper | None = None) -> str:
    """
    Show a GUI window for user feedback on generated exam.
    Reuses the same browser tab for multiple feedback requests.

    Args:
        exam_content: The generated exam content to display
        title: Title for the feedback window
        logger: Optional logger (LoggerWrapper or logging.Logger) for GUI events.
                If None, uses module-level logger.

    Returns:
        str: User feedback (y/n or custom feedback)
    """
    log = logger or logging.getLogger(__name__)
    try:
        return _get_feedback_via_browser(exam_content, title, log)
    except Exception as e:
        log.error(f"Error in GUI feedback: {e}")
        log.info("Falling back to console input...")
        log.info(f"Generated Exam:\n{exam_content}\n")
        return input("Is this exam ok? (y-accept / n-reject / your feedback to regenerate): ")


def _ensure_server_running(log):
    """Start the feedback server and open browser if not already running."""
    global _server_thread, _httpd, _browser_opened

    with _session_lock:
        if _httpd is not None:
            return

        class ReusableTCPServer(socketserver.TCPServer):
            allow_reuse_address = True

        class FeedbackHandler(http.server.BaseHTTPRequestHandler):
            def _handle_submit_params(self, query: str) -> bool:
                try:
                    if not query:
                        return False
                    params = urllib.parse.parse_qs(query)
                    if "decision" not in params and "feedback" not in params:
                        return False
                    decision = (params.get("decision", ["custom"])[0]).lower()
                    feedback = (params.get("feedback", [""])[0]).strip()
                    with _session_lock:
                        if decision == "accept":
                            _session["result_container"]["value"] = "y"
                        elif decision == "reject":
                            _session["result_container"]["value"] = "n"
                        else:
                            _session["result_container"]["value"] = feedback
                        _session["ready"] = False
                        evt = _session["result_event"]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(_waiting_page().encode("utf-8"))
                    if evt:
                        evt.set()
                    return True
                except Exception as e:
                    _session["log"].debug(f"Exception in _handle_submit_params: {e}")
                    return False

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/" or parsed.path.startswith("/index.html"):
                    if self._handle_submit_params(parsed.query):
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    with _session_lock:
                        ready = _session["ready"]
                        content = _session["exam_content"]
                        title_val = _session["title"]
                    if ready:
                        self.wfile.write(_feedback_form_page(content, title_val).encode("utf-8"))
                    else:
                        self.wfile.write(_waiting_page().encode("utf-8"))
                elif self.path == "/favicon.ico":
                    self.send_response(404)
                    self.end_headers()
                elif self.path.startswith("/submit"):
                    if self._handle_submit_params(parsed.query):
                        return
                    self.send_response(400)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"Bad Request")
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path != "/submit":
                    self.send_response(404)
                    self.end_headers()
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = self.rfile.read(length).decode("utf-8")
                    data = urllib.parse.parse_qs(body)
                    decision = (data.get("decision", ["custom"])[0]).lower()
                    feedback = (data.get("feedback", [""])[0]).strip()
                    _session["log"].debug(f"POST data - decision: {repr(decision)}, feedback: {repr(feedback)}")
                    with _session_lock:
                        if decision == "accept":
                            _session["result_container"]["value"] = "y"
                        elif decision == "reject":
                            _session["result_container"]["value"] = "n"
                        else:
                            _session["result_container"]["value"] = feedback
                        _session["ready"] = False
                        evt = _session["result_event"]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(_waiting_page().encode("utf-8"))
                    if evt:
                        evt.set()
                except Exception as e:
                    _session["log"].error(f"Error processing POST request: {e}")
                    self.send_response(500)
                    self.end_headers()

            def log_message(self, format, *args):  # noqa: A003
                msg = format % args
                if "404" in msg or "500" in msg:
                    _session["log"].warning(msg)
                return

        _session["log"] = log
        _httpd = ReusableTCPServer(("127.0.0.1", GUI_FEEDBACK_PORT), FeedbackHandler)
        _server_thread = threading.Thread(target=_httpd.serve_forever, daemon=True)
        _server_thread.start()

        url = f"http://127.0.0.1:{GUI_FEEDBACK_PORT}/"
        log.info(f"Open this URL in your browser (same tab will be reused): {url}")

        if not _browser_opened:
            _browser_opened = True
            opened = False
            try:
                opened = webbrowser.open(url, new=0)
            except Exception:
                opened = False
            if not opened:
                try:
                    if platform.system() == "Darwin":
                        subprocess.run(["open", url], check=False)
                    elif platform.system() == "Windows":
                        os.startfile(url)  # type: ignore[attr-defined]
                    else:
                        subprocess.run(["xdg-open", url], check=False)
                except Exception:
                    pass


def _waiting_page():
    """Page shown after submit or while waiting for next exam."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta http-equiv="refresh" content="2;url=/" />
  <title>Exam Feedback</title>
  <style>
    body { font-family: -apple-system, system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 0; background: #0f172a; color: #e5e7eb; }
    .container { max-width: 1000px; margin: 0 auto; padding: 24px; }
    .card { background: #111827; border: 1px solid #374151; border-radius: 10px; padding: 16px; }
    .muted { color: #9CA3AF; font-size: 13px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Thank you!</h1>
      <p class="muted">Waiting for a template... This page will refresh automatically.</p>
    </div>
  </div>
</body>
</html>"""


def _feedback_form_page(content: str, title: str) -> str:
    """Full feedback form page."""
    content_escaped = html.escape(content)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 0; background: #0f172a; color: #e5e7eb; }}
    .container {{ max-width: 1000px; margin: 0 auto; padding: 24px; }}
    .card {{ background: #111827; border: 1px solid #374151; border-radius: 10px; padding: 16px; }}
    h1 {{ font-size: 20px; margin: 0 0 8px; }}
    .exam {{ background: #0b1220; border: 1px solid #1f2937; border-radius: 8px; padding: 12px; white-space: pre-wrap; overflow: auto; max-height: 45vh; }}
    .actions {{ margin-top: 14px; }}
    .row {{ margin-bottom: 10px; }}
    textarea {{ width: 100%; height: 120px; border-radius: 8px; border: 1px solid #374151; background: #0b1220; color: #e5e7eb; padding: 8px; }}
    button {{ background: #4F46E5; color: white; border: none; padding: 10px 14px; border-radius: 8px; cursor: pointer; }}
    button:hover {{ background: #4338CA; }}
    .radio {{ margin-right: 18px; }}
    .muted {{ color: #9CA3AF; font-size: 13px; }}
  </style>
  <script>
    let formSubmitted = false;
    function onDecisionChange(value) {{
      const area = document.getElementById('feedback');
      area.disabled = (value !== 'custom');
    }}
    function submitForm(event) {{
      if (formSubmitted) return;
      formSubmitted = true;
      event.preventDefault();
      const decision = document.querySelector('input[name=decision]:checked').value;
      const feedback = document.getElementById('feedback').value;
      const body = new URLSearchParams();
      body.append('decision', decision);
      body.append('feedback', feedback);
      fetch('/submit', {{ method: 'POST', body }})
        .then(response => response.text())
        .then(html => {{
          document.open();
          document.write(html);
          document.close();
        }})
        .catch(error => {{
          formSubmitted = false;
          document.forms[0].submit();
        }});
    }}
    function onFeedbackInput() {{
      const customRadio = document.querySelector('input[name=decision][value=custom]');
      if (!customRadio.checked) {{ customRadio.checked = true; onDecisionChange('custom'); }}
    }}
    function onFeedbackKeyDown(event) {{
      if (event.key === 'Enter' && !event.shiftKey && !event.ctrlKey && !event.metaKey) {{ event.preventDefault(); submitForm(event); }}
    }}
    window.addEventListener('DOMContentLoaded', () => {{
      onDecisionChange('custom');
      document.getElementById('feedback').addEventListener('input', onFeedbackInput);
      document.getElementById('feedback').addEventListener('keydown', onFeedbackKeyDown);
    }});
  </script>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Generated Exam Review</h1>
      <div class="exam">{content_escaped}</div>
      <form class="actions" onsubmit="submitForm(event)" method="post" action="/submit">
        <div class="row">
          <label class="radio"><input type="radio" name="decision" value="accept" onchange="onDecisionChange('accept')"> Accept</label>
          <label class="radio"><input type="radio" name="decision" value="reject" onchange="onDecisionChange('reject')"> Reject</label>
          <label class="radio"><input type="radio" name="decision" value="custom" checked onchange="onDecisionChange('custom')"> Provide feedback</label>
        </div>
        <div class="row">
          <textarea id="feedback" name="feedback" placeholder="Type your feedback here…"></textarea>
          <div class="muted">Enter to submit. Accept/Reject will ignore feedback.</div>
        </div>
        <button type="submit">Submit</button>
      </form>
    </div>
  </div>
</body>
</html>"""


def _get_feedback_via_browser(exam_content: str, title: str, log) -> str:
    """Serve feedback via long-lived browser session (same tab)."""
    _ensure_server_running(log)

    result_event = threading.Event()
    result_container = {"value": None}

    with _session_lock:
        _session["exam_content"] = exam_content
        _session["title"] = title
        _session["ready"] = True
        _session["result_container"] = result_container
        _session["result_event"] = result_event

    # If browser tab is on waiting page, it will auto-refresh and get the new form
    # If it's the first time, we already opened the browser
    time.sleep(0.3)

    result_event.wait(timeout=1200)

    with _session_lock:
        _session["result_event"] = None
        value = result_container["value"]

    log.debug(f"Browser feedback result: {repr(value)}")
    if value is None:
        log.debug("No response received, returning 'n'")
        return "n"
    return value


if __name__ == "__main__":
    sample_exam = """
def question_1():
    return {
        "question": "What is the trend in this time series?",
        "options": ["A) Increasing", "B) Decreasing", "C) Stable", "D) Cyclical"],
        "correct_answer": "A",
        "question_type": "multiple_choice",
        "ts": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    }
"""

    feedback = get_user_feedback_gui(sample_exam, "Test Feedback Window")
    print(f"Received feedback: {feedback}")
