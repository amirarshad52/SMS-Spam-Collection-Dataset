import unittest
import json
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from app import ThreadingHTTPServer, Handler


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/api/"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def send(self, text):
        request = Request(self.url+"predict", json.dumps({"message": text}).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request) as r:
            return json.load(r)["label"]

    def test_predictions(self):
        self.assertEqual(self.send("Hey, are we meeting after class?"), "ham")
        self.assertEqual(self.send("Free entry! You have won a £1000 cash prize. Call now to claim!"), "spam")
        self.assertEqual(self.send("🙂"), "unknown")

    def test_validation(self):
        for text in (" ", None, 42, "x"*2001):
            with self.assertRaises(HTTPError) as error:
                self.send(text)
            self.assertEqual(error.exception.code, 400)

    def test_health(self):
        with urlopen(self.url+"health") as response:
            self.assertEqual(json.load(response)["status"], "ok")
