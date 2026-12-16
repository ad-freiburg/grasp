import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient

from grasp import server
from grasp.configs import ServerConfig


def test_live_cancelled_worker(monkeypatch):
    release = threading.Event()

    def generate(task, input, *args, **kwargs):
        yield {"type": "step", "input": input}
        if input == "first":
            # the cancelled worker is still in a step when the next request starts
            release.wait(timeout=10)
        yield {"type": "output", "input": input}
        return {}

    apps = []
    monkeypatch.setattr(server, "generate", generate)
    monkeypatch.setattr(
        server,
        "setup",
        lambda config: ([SimpleNamespace(kg="wikidata")], {}),
    )
    monkeypatch.setattr(server, "load_notes", lambda config: ([], {}))
    monkeypatch.setattr(server, "load_example_indices", lambda *args: None)
    monkeypatch.setattr(
        server.uvicorn,
        "run",
        lambda app, **kwargs: apps.append(app),
    )
    server.serve(ServerConfig())

    request = {"task": "sparql-qa", "knowledge_graphs": ["wikidata"]}
    with TestClient(apps[0]).websocket_connect("/live") as ws:
        ws.send_json({**request, "input": "first"})
        assert ws.receive_json()["input"] == "first"
        ws.send_json({"cancel": True})
        assert ws.receive_json() == {"cancelled": True}

        ws.send_json({**request, "input": "second"})
        assert ws.receive_json() == {"type": "step", "input": "second"}
        release.set()
        ws.send_json({})
        assert ws.receive_json() == {"type": "output", "input": "second"}
