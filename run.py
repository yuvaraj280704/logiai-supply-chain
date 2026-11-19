"""
LogiAI - Runner Script
Allows starting the Streamlit application using:
python run.py
"""
import os
import sys
import subprocess
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent
    app_file = base_dir / "app.py"
    
    if not app_file.exists():
        print(f"Error: Could not find application entrypoint at {app_file}")
        sys.exit(1)

    print("=" * 65)
    print(" 🚀 Launching LogiAI – Supply Chain Delivery Risk Prediction System")
    print("=" * 65)
    print(f" Python Interpreter: {sys.executable}")
    print(f" Application File:   {app_file}")
    print(" Starting Streamlit web server...")
    print("=" * 65)
    print(" Press Ctrl+C in terminal to stop the server.\n")

    # Command to execute streamlit using current python interpreter
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file)
    ]
    
    # Append any extra command line flags passed by the user
    if len(sys.argv) > 1:
        cmd.extend(sys.argv[1:])

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n✓ LogiAI application stopped by user.")
    except Exception as e:
        print(f"\nExecution error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
