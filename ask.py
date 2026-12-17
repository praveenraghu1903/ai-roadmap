import json
import requests

URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:1b"

history = [{
    "role": "system",
    "content": "You are a helpful assistant for a tile and marble shop. Keep answers short."
}]

def chat(user_msg):
    history.append({"role": "user", "content": user_msg})
    payload = {
        "model": MODEL,
        "messages": history,
        "stream": True,
        "options": {"temperature": 0.3, "top_p": 0.9, "num_predict": 300},
    }
    reply = ""
    with requests.post(URL, json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            chunk = data.get("message", {}).get("content", "")
            print(chunk, end="", flush=True)
            reply += chunk
            if data.get("done"):
                tps = data["eval_count"] / (data["eval_duration"] / 1e9)
                print(f"\n[{tps:.1f} tokens/sec]")
    history.append({"role": "assistant", "content": reply})

if __name__ == "__main__":
    print("Chat started. Type 'quit' to exit, 'reset' to clear memory.\n")
    while True:
        msg = input("You: ").strip()
        if msg.lower() == "quit":
            break
        if msg.lower() == "reset":
            del history[1:]
            print("Memory cleared.\n")
            continue
        if not msg:
            continue
        print("Bot: ", end="")
        try:
            chat(msg)
        except requests.exceptions.ConnectionError:
            print("Cannot reach Ollama. Is it running?")
            history.pop()
        print()