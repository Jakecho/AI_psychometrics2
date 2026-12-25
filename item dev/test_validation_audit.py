"""Offline regression cases. These fixtures are not estimates of clinical performance."""
import csv
import io
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import core
import validation_audit as audit
import specialist_workflow as sw
import storage
from test_specialist_workflow import environment, task_case, run, evidence_payload


def pair(disagreement=False):
    case, item = task_case()
    case["author"] = "Fixture author"
    case = storage.save_case(sw.approve_key(case, item["id"], "Fixture SME", "Fixture evidence"))
    case, _, _ = run(case, "item_validation", pass_type="solve", disagreement=disagreement)
    case, _, _ = run(case, "item_validation", pass_type="compare")
    return case


def test_new_solve_cannot_reuse_older_agreement_or_rationale(environment):
    case = pair()
    def no_claims(result):
        for option in result["payload"]["option_rationales"]:
            option.update(evidence_claim_ids=[], fact_ids=[])
    case, _, draft = run(case, "rationale_writing", mutate=no_claims)
    case, _, _ = run(case, "item_validation", pass_type="solve", disagreement=True)
    item = case["items"][0]
    assert sw._current_review(case, item, "compare") is None
    assert any("blinded key comparison" in v for v in sw.review_findings(case, item))
    assert next(audit.candidates([case]))["prediction"] is None
    with pytest.raises(ValueError, match="resolved comparison"):
        sw.build_request(case, item, "rationale_writing", "openai")
    with pytest.raises(ValueError, match="resolved comparison"):
        sw.accept_proposal(case, draft, "Fixture SME")
    case, _, _ = run(case, "item_validation", pass_type="compare")
    assert next(audit.candidates([case]))["prediction"] is True


@pytest.mark.parametrize("stage", ["solve", "compare"])
def test_failed_retry_is_not_a_pass(environment, stage):
    case = pair()
    item = case["items"][0]
    request = sw.build_request(case, item, "item_validation", "anthropic", pass_type=stage)
    failure = sw.specialist_run(case, item, request, "item_validation",
                                dict(provider="anthropic", model="mock-claude"), error="mock timeout")
    case["specialist_runs"].append(failure)
    assert sw._current_review(case, item, "compare") is None
    assert any("incomplete" in v for v in sw.review_findings(case, item))
    assert next(audit.candidates([case]))["prediction"] is None


@pytest.mark.parametrize("field", ["source_id", "locator", "source_date"])
def test_fabricated_citation_rejected(field):
    case, item = task_case()
    data = evidence_payload()
    data["claims"][0][field] = "invented"
    with pytest.raises(ValueError):
        sw.accept_evidence(case, item["id"], data, "Reviewer")


def reference(rows, labels):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=audit.FIELDS)
    writer.writeheader()
    for row, ref in zip(csv.DictReader(io.StringIO(audit.template(rows))), labels):
        writer.writerow(row | dict(reference=ref, reviewer="Reviewer", evidence="Synthetic section 3"))
    return out.getvalue().encode()


def test_defect_metrics_use_external_labels_and_count_exclusions(environment):
    cases = [pair(d) for d in [True, True, False, False, False, True, False]]
    cases[4]["version"] += 1
    rows = list(audit.candidates(cases))
    assert "prediction" not in audit.template(rows)
    labels = ["error", "supported", "supported", "error", "supported", "uncertain", ""]
    scored, missing, uncertain, _ = audit.compare_labels(rows, reference(rows, labels))
    assert (missing, uncertain) == ({"supported": 1}, 1)
    assert [r["result"] for r in scored] == ["TP", "FP", "TN", "FN"]
    assert [r[3] for r in audit.metrics(scored)] == [.5]*4
    assert list(audit.metrics(scored))[0][-1] == pytest.approx((.15004,.84996), abs=.0001)


def test_defect_coverage_includes_incomplete_reviews():
    rows = [dict(case_id=f"c{i}", item_id=f"i{i}", version="1", snapshot="current",
                 excluded=set(), route="mock", prediction=p)
            for i, p in enumerate([True, True, None, None])]
    scored, pending, uncertain, stale = audit.compare_labels(
        rows, reference(rows, ["error", "error", "error", "supported"])
    )
    assert (pending, uncertain, stale) == ({"error": 1, "supported": 1}, 0, 0)
    assert next(m for m in audit.metrics(scored) if m[0] == "Recall")[1:4] == (2, 2, 1)
    assert audit.defect_coverage(scored, pending) == (2, 2, 3)
    assert audit.defect_coverage([], pending) == (0, 0, 1)


def test_distinct_denominators_and_shared_case_intervals():
    results = [dict(case_id=str(i), result=r) for i,r in enumerate(["TP"]*3 + ["FP"] + ["TN"]*4 + ["FN"]*2)]
    assert [r[3] for r in audit.metrics(results)] == [.7, .75, .6, .8]
    assert list(audit.metrics([results[5]]))[1][3] is None
    assert all(r[-1] is None for r in audit.metrics(results + [results[0]]))


def test_labels_reject_duplicates_stale_self_review_and_missing_evidence(environment):
    rows = list(audit.candidates([pair()]))
    raw = reference(rows, ["error"])
    for invalid in (raw+raw.splitlines(keepends=True)[1], raw.replace(b"Reviewer", b"Fixture SME"),
                    raw.replace(b"Reviewer", b"Fixture author"), raw.replace(b"Synthetic section 3",b""),
                    raw.replace(rows[0]["item_id"].encode(), b"unknown"), raw.replace(b"error",b"yes")):
        with pytest.raises(ValueError):
            audit.compare_labels(rows, invalid)


def test_outdated_rows_are_skipped_and_counted(environment):
    rows = list(audit.candidates([pair()]))
    raw = reference(rows, ["error"])
    for old in (raw.replace(rows[0]["snapshot"].encode(), b"old"),
                raw.replace(f',{rows[0]["version"]},'.encode(), b",0,")):
        scored, missing, uncertain, stale = audit.compare_labels(rows, old)
        assert (scored, missing, uncertain, stale) == ([], {}, 0, 1)
    assert audit.compare_labels(rows, raw)[3] == 0


def test_studio_panel_and_source_attestation(environment):
    app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=35).run()
    assert not app.exception and any("unmeasured" in c.value for c in app.info)
    cid = app.session_state["itemdev_active"]["standalone"]
    def decision():
        app.text_input(key=cid+"::reviewer").set_value("Reviewer")
        app.selectbox(key=cid+"::review_decision").select("Ready for pilot")
        app.selectbox(key=cid+"::review_content").select("4 · Accept")
        app.text_area(key=cid+"::review_comments").set_value("Synthetic guideline, version 1, section 2")
        app.checkbox(key=cid+"::review_confirm").check()
        next(b for b in app.button if b.label=="Record review decision").click().run()
        assert not app.exception
    decision()
    assert any("clinical source check" in msg.value for msg in app.error)
    app.checkbox(key=cid+"::review_evidence_confirm").check()
    decision()
    assert any("item sign-offs" in msg.value for msg in app.error)
    assert not app.session_state["itemdev_cases"][cid]["reviews"]
    storage.save_case(sign_off(app.session_state["itemdev_cases"][cid]))
    app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=35).run()
    app.checkbox(key=cid+"::review_evidence_confirm").check()
    decision()
    assert app.session_state["itemdev_cases"][cid]["reviews"][-1]["clinical_source_check"]


def sign_off(case):
    """Approve every displayed key and record a human clinical review, with no decision model."""
    for item in case["items"]:
        case = sw.approve_key(case, item["id"], "Fixture SME", "Fixture evidence")
        case = sw.record_human_decision(case, item["id"], "Fixture SME", "Fixture evidence", "clinical_review")
    return case


def test_hand_written_items_need_key_and_clinical_signoff(environment):
    case = core.new_case("standalone", example=True)
    assert not any(i.get("decision_workflow") for i in case["items"])
    assert all("confirm the displayed option key" in v for v in sw.release_findings(case)) and sw.release_findings(case)
    keyed = case
    for item in case["items"]:
        keyed = sw.approve_key(keyed, item["id"], "Fixture SME", "Fixture evidence")
    assert all("human clinical review" in v for v in sw.release_findings(keyed)) and sw.release_findings(keyed)
    signed = sign_off(case)
    assert sw.release_findings(signed) == []
    signed["items"][0]["lead_in"] += " Revised."                       # an edit withdraws the sign-off
    assert len(sw.release_findings(signed)) == 1
    assert sw.release_findings(pair()) == []                            # an agreeing blinded comparison also satisfies it
    assert sw.release_findings(pair(True))


def test_release_requires_signoffs_and_a_second_person(environment):
    app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=35).run()
    cid = app.session_state["itemdev_active"]["standalone"]
    case = app.session_state["itemdev_cases"][cid]
    case["author"] = "Fixture author"
    storage.save_case(sign_off(case))
    app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=35).run()
    def approve(reviewer):
        app.selectbox(key=cid+"::review_stage").select("Release decision")
        app.text_input(key=cid+"::reviewer").set_value(reviewer)
        app.selectbox(key=cid+"::review_decision").select("Approved for use")
        app.selectbox(key=cid+"::review_content").select("4 · Accept")
        app.text_area(key=cid+"::review_comments").set_value("Synthetic guideline, version 1, section 2")
        app.checkbox(key=cid+"::review_confirm").check()
        app.checkbox(key=cid+"::review_evidence_confirm").check()
        next(b for b in app.button if b.label=="Record review decision").click().run()
        assert not app.exception
        return app.session_state["itemdev_cases"][cid]["review_status"]
    assert approve("fixture AUTHOR ") == "Draft"
    assert any("different person" in msg.value for msg in app.error)
    assert approve("Second reviewer") == "Approved for use"


def test_deleted_stage_remains_visible_but_unscored(environment):
    case = pair()
    case["stages"].clear()
    assert next(audit.candidates([case]))["prediction"] is None


def test_independent_labels_upload_and_display(environment):
    case = pair(True)
    app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=35).run()
    rows = list(audit.candidates(app.session_state["itemdev_cases"].values()))
    incomplete_id = next(r["item_id"] for r in rows if r["prediction"] is None)
    raw = reference(rows, [
        "error" if r["case_id"] == case["id"] or r["item_id"] == incomplete_id else "" for r in rows
    ])
    app.file_uploader(key="validation_reference_csv").upload("review.csv", raw, "text/csv").run()
    assert not app.exception
    next(c for c in app.checkbox if c.label.startswith("The reference labels")).check().run()
    assert not app.exception
    assert any("Detected errors 1" in m.value for m in app.markdown)
    assert any("Confirmed defects flagged: 1/2 (50.0%)" in m.value for m in app.markdown)
    assert any("confirmed defects 1" in m.value for m in app.markdown)
    assert any("Precision" in df.value.to_string() for df in app.dataframe)


@pytest.mark.parametrize("status", ["Ready for pilot", "Approved for use"])
def test_new_validation_reopens_release_and_blocks_stale_signoff(environment, status):
    case = pair()
    case["review_status"] = status
    case["reviews"] = [dict(case_version=case["version"], valid=True, decision=status)]
    released = storage.save_case(case)
    assert released["review_status"] == status
    latest, _, _ = run(released, "item_validation", pass_type="solve", disagreement=True)
    assert latest["review_status"] == "Draft"
    assert latest["version"] == released["version"]
    latest, _, _ = run(latest, "item_validation", pass_type="compare")
    assert next(audit.candidates([latest]))["prediction"] is True
    with pytest.raises(ValueError, match="validation"):
        storage.save_case(released)
    saved = storage.load_library()["cases"][case["id"]]
    assert saved["review_status"] == "Draft"
    assert not saved["reviews"][0]["valid"] and saved["reviews"][0]["requires_reassessment"]


@pytest.mark.parametrize("role, name, wrong", [
    ("item_drafting", "OPENAI_API_KEY", "sk-ant-test-only"),
    ("item_validation", "ANTHROPIC_API_KEY", "sk-proj-test-only"),
])
def test_server_key_provider_mismatch(environment, monkeypatch, role, name, wrong):
    import ai_adapter
    monkeypatch.setenv(name, wrong)
    route = ai_adapter.specialist_config(role)
    assert not route["configured"]
    assert wrong not in str(route)


def test_stale_draft_cannot_restore_an_old_approval(environment):
    from copy import deepcopy
    case = pair()
    updated = deepcopy(case)
    updated["patient"] += " Revised context."
    saved = storage.save_case(updated)
    case["review_status"] = "Approved for use"
    with pytest.raises(storage.StaleReview):
        storage.save_case(case)
    assert storage.load_library()["cases"][case["id"]] == saved
