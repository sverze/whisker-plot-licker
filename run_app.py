#!/usr/bin/env python3
"""
Convenient startup script for Whisker Plot Data Extractor.
Supports API key via environment variable or command line.
"""

import os
import sys
import subprocess
import argparse


def main():
    parser = argparse.ArgumentParser(description='Start Whisker Plot Data Extractor')
    parser.add_argument('--api-key', help='Anthropic API key')
    parser.add_argument('--port', type=int, default=8501, help='Port to run Streamlit on')
    parser.add_argument('--host', default='localhost', help='Host to run Streamlit on')
    
    args = parser.parse_args()
    
    # Set API key in environment if provided
    if args.api_key:
        os.environ['ANTHROPIC_API_KEY'] = args.api_key
        print(f"✅ API key set from command line")
    elif os.getenv('ANTHROPIC_API_KEY'):
        print(f"✅ API key found in environment variables")
    else:
        print("ℹ️  No API key provided. Claude API will be disabled.")
        print("   Set ANTHROPIC_API_KEY environment variable or use --api-key flag")
    
    # Build streamlit command
    streamlit_cmd = [
        sys.executable, '-m', 'streamlit', 'run', 'app.py',
        '--server.port', str(args.port),
        '--server.address', args.host,
        '--theme.base', 'light'
    ]
    
    # Add API key as argument to pass to app.py
    if args.api_key:
        streamlit_cmd.extend(['--', '--api-key', args.api_key])
    
    print(f"🚀 Starting Whisker Plot Data Extractor on http://{args.host}:{args.port}")
    print("   Press Ctrl+C to stop")
    print()
    
    try:
        subprocess.run(streamlit_cmd, check=True)
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting application: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())