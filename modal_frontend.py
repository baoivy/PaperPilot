"""CPU-only UI preview: modal deploy modal_frontend.py."""
import modal

app = modal.App("paperpilot-frontend-preview")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("streamlit>=1.39,<2", "requests>=2.32,<3")
         .env({"PAPERPILOT_PREVIEW": "true"})
         .add_local_dir("frontend", remote_path="/app/frontend"))


@app.function(image=image, cpu=1, memory=2048, min_containers=0,
              max_containers=1, scaledown_window=60, timeout=900)
@modal.concurrent(max_inputs=100)
@modal.web_server(8501, startup_timeout=120)
def web():
    import subprocess

    subprocess.Popen([
        "streamlit", "run", "/app/frontend/app.py", "--server.address=0.0.0.0",
        "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false",
    ])
