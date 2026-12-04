from app.services import resume_cache


def test_cached_profile_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(
        resume_cache,
        "_CACHE_DB",
        tmp_path / "resume-cache.sqlite3",
    )
    digest = "a" * 64
    profile = {
        "full_name": "Test Candidate",
        "technical_skills": ["Python", "FastAPI"],
        "projects": [],
    }

    assert resume_cache.get_cached_profile(digest) is None

    resume_cache.cache_profile(digest, profile)

    assert resume_cache.get_cached_profile(digest) == profile


def test_different_file_hashes_do_not_share_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(
        resume_cache,
        "_CACHE_DB",
        tmp_path / "resume-cache.sqlite3",
    )
    resume_cache.cache_profile("first-file-hash", {"full_name": "First"})

    assert resume_cache.get_cached_profile("second-file-hash") is None
