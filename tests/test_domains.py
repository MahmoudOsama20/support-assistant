"""Domain packs: shop is the default; wallet keeps v1 behaviour."""
from __future__ import annotations

import pytest

from agent.messages import text_for
from domains import DEFAULT_DOMAIN, DOMAINS, get_domain
from rag.answer import DEFAULT_ROLE, SYSTEM_TEMPLATE
from rag.guard import foreign_host
from service.settings import Settings


def test_default_domain_is_shop_and_packs_are_complete() -> None:
    assert DEFAULT_DOMAIN == "shop"
    for pack in DOMAINS.values():
        assert pack.kb_dir.is_dir(), pack.kb_dir
        assert len(list(pack.kb_dir.glob("kb_*.md"))) == pack.kb_doc_count
        assert pack.official_domain.endswith(".example")
    with pytest.raises(ValueError):
        get_domain("bank")


def test_messages_follow_the_domain() -> None:
    assert "Delta Cart" in text_for("out_of_scope", "en", "shop")
    assert "Nile Wallet" in text_for("out_of_scope", "en")  # default stays v1
    assert text_for("no_rows", "ar", "shop") == text_for("no_rows", "ar", "wallet")  # shared fallbacks


def test_official_hosts_of_every_domain_pass_the_link_filter() -> None:
    assert foreign_host("write to help@deltacart.example") is None
    assert foreign_host("see nilewallet.example/help") is None
    assert foreign_host("go to fast-refund.example") == "fast-refund.example"


def test_wallet_prompt_is_byte_identical_to_v1() -> None:
    # The v1 LLM cache is keyed on the prompt; the default role must not change it.
    assert SYSTEM_TEMPLATE.splitlines()[0] == "{assistant_role}"
    assert DEFAULT_ROLE == "You are the customer-support assistant of Nile Wallet, a digital wallet in Egypt."


def test_settings_resolve_paths_from_the_domain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOMAIN", raising=False)
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.delenv("REFERENCE_DATE", raising=False)
    s = Settings(_env_file=None)
    assert s.domain == "shop" and s.resolved_db_path == get_domain("shop").db_path
    assert s.resolved_reference_date == get_domain("shop").reference_date
    monkeypatch.setenv("DOMAIN", "wallet")
    assert Settings(_env_file=None).resolved_db_path.name == "support.db"
    monkeypatch.setenv("DOMAIN", "bank")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
