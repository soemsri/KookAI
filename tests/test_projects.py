import os
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import main


class ProjectDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self._custom_tmp = tempfile.TemporaryDirectory()
        self._custom_file = os.path.join(self._custom_tmp.name, "custom_projects.json")
        self._custom_patch = mock.patch.object(
            main, "CUSTOM_PROJECTS_FILE", self._custom_file
        )
        self._custom_patch.start()

    def tearDown(self):
        self._custom_patch.stop()
        self._custom_tmp.cleanup()
    def test_lists_only_directories_from_configured_roots(self):
        with tempfile.TemporaryDirectory() as projects_root:
            os.mkdir(os.path.join(projects_root, "agy-mobile"))
            os.mkdir(os.path.join(projects_root, "VirtualOffice"))
            os.mkdir(os.path.join(projects_root, ".hidden"))
            with open(os.path.join(projects_root, "README.txt"), "w", encoding="utf-8"):
                pass

            with mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)):
                self.assertEqual(
                    main.get_desktop_projects(),
                    ["agy-mobile", "VirtualOffice"],
                )

    def test_does_not_add_hard_coded_or_app_sibling_projects(self):
        with (
            tempfile.TemporaryDirectory() as projects_root,
            tempfile.TemporaryDirectory() as releases_root,
        ):
            os.mkdir(os.path.join(projects_root, "real-project"))
            os.mkdir(os.path.join(releases_root, "release-id"))

            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)),
                mock.patch.object(
                    main, "APP_DIR", os.path.join(releases_root, "current-release")
                ),
            ):
                self.assertEqual(main.get_desktop_projects(), ["real-project"])

    def test_resolves_only_projects_in_configured_roots(self):
        with (
            tempfile.TemporaryDirectory() as projects_root,
            tempfile.TemporaryDirectory() as releases_root,
        ):
            expected = os.path.join(projects_root, "real-project")
            os.mkdir(expected)
            os.mkdir(os.path.join(releases_root, "release-id"))

            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)),
                mock.patch.object(
                    main, "APP_DIR", os.path.join(releases_root, "current-release")
                ),
            ):
                self.assertEqual(
                    main.resolve_project_directory("real-project"),
                    expected,
                )
                with self.assertRaises(ValueError):
                    main.resolve_project_directory("release-id")
                with self.assertRaises(ValueError):
                    main.resolve_project_directory("../real-project")

    def test_preserves_legacy_ginraidee_display_name_mapping(self):
        with tempfile.TemporaryDirectory() as projects_root:
            expected = os.path.join(projects_root, "GinRaiD")
            os.mkdir(expected)

            with mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)):
                self.assertEqual(main.get_desktop_projects(), ["GinRaiDee"])
                self.assertEqual(
                    main.resolve_project_directory("GinRaiDee"),
                    expected,
                )

    def test_creates_project_in_first_configured_root(self):
        with (
            tempfile.TemporaryDirectory() as primary_root,
            tempfile.TemporaryDirectory() as secondary_root,
        ):
            with mock.patch.object(
                main,
                "PROJECTS_ROOTS",
                (primary_root, secondary_root),
            ):
                project, project_path = main.create_project_directory("แอปใหม่")

                self.assertEqual(project, "แอปใหม่")
                self.assertEqual(project_path, os.path.join(primary_root, "แอปใหม่"))
                self.assertTrue(os.path.isdir(project_path))
                self.assertFalse(
                    os.path.exists(os.path.join(secondary_root, "แอปใหม่"))
                )

    def test_rejects_duplicate_project_names_case_insensitively(self):
        with tempfile.TemporaryDirectory() as projects_root:
            os.mkdir(os.path.join(projects_root, "Existing"))

            with mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)):
                with self.assertRaises(FileExistsError):
                    main.create_project_directory("existing")

    def test_rejects_unsafe_or_nonportable_project_names(self):
        invalid_names = [
            "",
            "   ",
            ".hidden",
            "..",
            "../escape",
            r"..\escape",
            "bad:name",
            "trailing.",
            "CON",
            "control\x00name",
        ]

        with tempfile.TemporaryDirectory() as projects_root:
            with mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)):
                for name in invalid_names:
                    with self.subTest(name=name):
                        with self.assertRaises(ValueError):
                            main.create_project_directory(name)

    def test_skips_entry_when_commonpath_raises_value_error(self):
        with tempfile.TemporaryDirectory() as projects_root:
            os.mkdir(os.path.join(projects_root, "alpha"))
            os.mkdir(os.path.join(projects_root, "bad-junction"))
            os.mkdir(os.path.join(projects_root, "zeta"))

            original_commonpath = os.path.commonpath

            def fake_commonpath(paths):
                if any("bad-junction" in p for p in paths):
                    raise ValueError("Paths don't have the same drive")
                return original_commonpath(paths)

            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)),
                mock.patch.object(main.os.path, "commonpath", side_effect=fake_commonpath),
            ):
                self.assertEqual(main.get_desktop_projects(), ["alpha", "zeta"])

    def test_adds_resolves_and_removes_custom_project_folder(self):
        with (
            tempfile.TemporaryDirectory() as projects_root,
            tempfile.TemporaryDirectory() as external_parent,
        ):
            external_dir = os.path.join(external_parent, "MyExternalApp")
            os.mkdir(external_dir)
            media_file = os.path.join(external_dir, "demo.png")
            with open(media_file, "wb") as f:
                f.write(b"png")

            with mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)):
                name, path = main.add_custom_project_folder(external_dir)
                self.assertEqual(name, "MyExternalApp")
                self.assertEqual(path, os.path.abspath(external_dir))
                self.assertIn("MyExternalApp", main.get_desktop_projects())
                self.assertEqual(
                    main.resolve_project_directory("MyExternalApp"),
                    os.path.abspath(external_dir),
                )
                self.assertIsNotNone(main.is_allowed_media_path(media_file))

                # Adding the same folder again is idempotent
                name2, path2 = main.add_custom_project_folder(external_dir)
                self.assertEqual((name2, path2), (name, path))
                self.assertEqual(main.get_desktop_projects().count("MyExternalApp"), 1)

                # Removing unlinks without deleting directory on disk
                self.assertTrue(main.remove_custom_project_folder("MyExternalApp"))
                self.assertNotIn("MyExternalApp", main.get_desktop_projects())
                self.assertTrue(os.path.isdir(external_dir))

    def test_auto_disambiguates_colliding_custom_folder_name(self):
        with (
            tempfile.TemporaryDirectory() as projects_root,
            tempfile.TemporaryDirectory() as external_parent,
        ):
            os.mkdir(os.path.join(projects_root, "SharedName"))
            external_dir = os.path.join(external_parent, "SharedName")
            os.mkdir(external_dir)

            with mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)):
                name, _ = main.add_custom_project_folder(external_dir)
                self.assertEqual(name, "SharedName (2)")
                self.assertEqual(
                    main.get_desktop_projects(),
                    ["SharedName", "SharedName (2)"],
                )

    def test_rejects_missing_folder_and_duplicate_explicit_alias(self):
        with (
            tempfile.TemporaryDirectory() as projects_root,
            tempfile.TemporaryDirectory() as external_parent,
        ):
            os.mkdir(os.path.join(projects_root, "Existing"))
            external_dir = os.path.join(external_parent, "Other")
            os.mkdir(external_dir)

            with mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)):
                with self.assertRaises(FileNotFoundError):
                    main.add_custom_project_folder(os.path.join(external_parent, "DoesNotExist"))
                with self.assertRaises(FileExistsError):
                    main.add_custom_project_folder(external_dir, custom_name="existing")

    def test_add_folder_and_browse_api_endpoints(self):
        with (
            tempfile.TemporaryDirectory() as projects_root,
            tempfile.TemporaryDirectory() as external_parent,
        ):
            external_dir = os.path.join(external_parent, "ApiExternal")
            os.mkdir(external_dir)

            with (
                mock.patch.object(main, "PROJECTS_ROOTS", (projects_root,)),
                mock.patch.object(main, "verify_authorization", return_value=None),
            ):
                client = TestClient(main.app)

                with mock.patch.object(
                    main, "_open_native_folder_dialog", return_value=external_dir
                ):
                    browse_res = client.post("/api/projects/browse")
                    self.assertEqual(browse_res.status_code, 200)
                    self.assertEqual(
                        browse_res.json(),
                        {"status": "selected", "path": external_dir},
                    )

                add_res = client.post(
                    "/api/projects/add-folder",
                    json={"path": external_dir, "name": "CustomAlias"},
                )
                self.assertEqual(add_res.status_code, 201)
                add_data = add_res.json()
                self.assertEqual(add_data["project"], "CustomAlias")
                self.assertIn("CustomAlias", add_data["projects"])
                self.assertEqual(len(add_data["custom_projects"]), 1)

                list_res = client.get("/api/projects")
                self.assertEqual(list_res.status_code, 200)
                self.assertIn("CustomAlias", list_res.json()["projects"])
                self.assertEqual(
                    list_res.json()["custom_projects"][0]["name"],
                    "CustomAlias",
                )

                del_res = client.delete("/api/projects/custom/CustomAlias")
                self.assertEqual(del_res.status_code, 200)
                self.assertNotIn("CustomAlias", del_res.json()["projects"])


if __name__ == "__main__":
    unittest.main()
