import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest
class SmokeTest(unittest.TestCase):
    def test_app(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.metric),5)
        self.assertIn(app.metric[0].value,["Normal","Scratch","Pit"])
