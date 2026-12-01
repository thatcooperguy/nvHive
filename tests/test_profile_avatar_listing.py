"""``GET /v1/wizard/profiles`` hands a saved portrait's URL to the UI.

Create Agent's Generate Portrait and Upload write
``agent-profiles/avatars/<name>.<ext>`` and nothing into the profile's YAML,
so the listing returned ``avatar: ""`` for an agent that has a portrait and
every place that draws the agent (the Agents page, the composer picker, the
empty state, chat bubbles) fell back to its letter. Nothing ever asked the
avatar route for the file once the modal had closed.

The listing now fills in the avatar route's URL for a user profile with no
avatar of its own and a file under ``avatars/``. Built-in rows, and a profile
whose YAML names an avatar, are left as they are.

The route function is called directly: no HTTP, no engine. ``NVH_HOME`` is the
conftest's throwaway home, which is also the one home the avatar route reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import nvh.api.server as server
from nvh.integrations.wizard.profiles import (
    AgentProfile,
    _profiles_dir,
    resolve_avatar,
    save_user_profile,
)
from nvh.integrations.workspace.storage import nvh_home

# The PNG signature and some padding: enough to be a file with known bytes.
_PNG = bytes.fromhex("89504e470d0a1a0a") + bytes(16)
URL = "/v1/wizard/profiles/my-helper/avatar"


def _save(name: str = "my-helper", home: Path | None = None, **fields: Any) -> None:
    profile = AgentProfile(name=name, title=name, description="", system_prompt="", **fields)
    save_user_profile(profile, home_dir=home)


def _portrait(filename: str, home: Path | None = None) -> None:
    """Leave a portrait the way Generate and Upload do: a file, nothing in the YAML."""
    folder = _profiles_dir(home) / "avatars"
    folder.mkdir(exist_ok=True)
    (folder / filename).write_bytes(_PNG)


async def _rows(home_dir: str | None = None) -> dict[str, dict[str, Any]]:
    listing = await server.wizard_profiles_list(home_dir=home_dir, _auth=None)
    return {row["name"]: row for row in listing["data"]["profiles"]}


async def test_a_user_profile_with_no_portrait_keeps_an_empty_avatar() -> None:
    _save()
    row = (await _rows())["my-helper"]
    assert row["built_in"] is False
    assert row["avatar"] == ""
    # Listing looks for portraits; it does not make the folder they go in.
    assert not (_profiles_dir() / "avatars").exists()


# One per file type the upload route writes.
@pytest.mark.parametrize("filename", ["my-helper.png", "my-helper.jpg", "my-helper.webp", "my-helper.svg"])
async def test_a_saved_portrait_is_listed_as_the_avatar_routes_url(filename: str) -> None:
    _save()
    _portrait(filename)
    assert (await _rows())["my-helper"]["avatar"] == URL
    # The URL leads somewhere: the avatar route's resolver serves that file.
    served = resolve_avatar("my-helper")
    assert served is not None and served[1] == _PNG


async def test_a_portrait_belongs_to_the_profile_it_is_named_after() -> None:
    _save("my-helper")
    _save("other-helper")
    _portrait("other-helper.png")
    # A folder is not a portrait, whatever it is called.
    (_profiles_dir() / "avatars" / "my-helper").mkdir()
    rows = await _rows()
    assert rows["other-helper"]["avatar"] == "/v1/wizard/profiles/other-helper/avatar"
    assert rows["my-helper"]["avatar"] == ""


async def test_an_avatar_the_profile_names_itself_is_left_alone() -> None:
    _save(avatar="https://example.com/me.png")
    _portrait("my-helper.png")
    assert (await _rows())["my-helper"]["avatar"] == "https://example.com/me.png"


async def test_built_in_rows_are_unchanged() -> None:
    before = await _rows()
    assert before and all(row["built_in"] for row in before.values())
    _save()
    _portrait("my-helper.png")
    # A file named after a built-in nobody copied changes nothing either.
    _portrait("wizard.png")
    after = await _rows()
    for name, row in before.items():
        assert after[name] == row, name
    assert after["wizard"]["avatar"] == "/v1/wizard/profiles/wizard/avatar"


async def test_a_user_copy_of_a_built_in_shows_its_own_portrait() -> None:
    # Saving under a built-in's name is the copy-and-edit path: a user profile.
    _save("coder")
    _portrait("coder.png")
    row = (await _rows())["coder"]
    assert row["built_in"] is False
    assert row["avatar"] == "/v1/wizard/profiles/coder/avatar"


async def test_a_listing_of_another_home_offers_no_url(tmp_path: Path) -> None:
    # The avatar route reads only the process's own home
    # (tests/test_api_auth_hardening.py), so it could not serve this file.
    elsewhere = tmp_path / "elsewhere"
    _save(home=elsewhere)
    _portrait("my-helper.png", home=elsewhere)
    assert (await _rows(str(elsewhere)))["my-helper"]["avatar"] == ""


async def test_naming_the_process_home_is_the_same_as_not_naming_it() -> None:
    _save()
    _portrait("my-helper.png")
    assert (await _rows(str(nvh_home()[0])))["my-helper"]["avatar"] == URL
