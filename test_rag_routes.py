import unittest

import app


class RagRouteTests(unittest.TestCase):
    def setUp(self):
        app.app.config["TESTING"] = True
        self.client = app.app.test_client()
        with self.client.session_transaction() as session:
            session["user_id"] = 1
            session["username"] = "namratha"
            session["email"] = "namrathapanchakshari@gmail.com"
            session["chat_document_ids"] = []
            session.pop("document_db_id", None)
            session.pop("document_path", None)
            session.pop("document_name", None)

    def test_account_pages_render(self):
        for path in ("/profile", "/settings", "/history"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            self.assertEqual(response.content_type, "text/html; charset=utf-8")

    def test_rag_status_endpoint(self):
        response = self.client.get("/api/rag/status")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["success"])
        self.assertIn("document_count", payload["rag"])

    def test_rag_settings_round_trip(self):
        response = self.client.post(
            "/api/user-settings",
            json={
                "rag_top_k": "4",
                "rag_citations": "true",
                "rag_fallback": "true",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["success"])
        self.assertEqual(payload["settings"]["rag_top_k"], "4")

    def test_document_chat_without_selected_document(self):
        response = self.client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "What is this about?"}],
                "mode": "document",
                "preferences": {},
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertFalse(payload["rag_used"])
        self.assertIn("No document is selected", payload["answer"])


if __name__ == "__main__":
    unittest.main()
