"""Clinical defect detection against external, independently adjudicated labels."""
from collections import Counter
import csv
import io
import math
import specialist_workflow as sw

FIELDS = ("case_id", "item_id", "version", "snapshot", "reference", "reviewer", "evidence")


def candidates(cases):
    """One observation per item, regardless of retries. Never treat key agreement as truth."""
    for case in cases:
        stages = {s["id"] for s in case["stages"]}
        for item in case["items"]:
            # Removing a stage keeps its items in the editor for manual repair.
            intact = item["stage_id"] in stages
            solve = compare = None
            if intact and case.get("specialist_runs"):
                solve = sw._current_review(case, item, "solve", strict_revision=True)
                compare = sw._current_review(case, item, "compare", strict_revision=True)
            status = sw.comparison_status(compare) if compare else None
            prediction = route = None
            if solve and status in {"agrees", "disagrees", "unresolved"}:
                prediction = bool(status != "agrees" or sw.review_has_findings(solve)
                                  or sw.review_has_findings(compare))
                route = " → ".join(f"{r['provider']} / {r['model']} (v{r['registry_version']})"
                                   for r in (solve, compare))
            author = case.get("author", "")
            key_owner = item.get("decision_workflow", {}).get("key_approval", {}).get("actor", "")
            yield dict(case_id=case["id"], item_id=item["id"], version=str(case["version"]),
                       snapshot=sw._signature([sw._key_signature(case, item) if intact else "unassigned",
                                               case.get("sources", []),
                                               item.get("sources", [])]),
                       excluded={str(n).strip().casefold() for n in (author, key_owner)},
                       prediction=prediction, route=route)


def template(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        record = {k: row[k] for k in FIELDS[:4]}
        if any(str(v).lstrip().startswith(("=", "+", "-", "@")) for v in record.values()):
            raise ValueError("Unsafe spreadsheet identifier. Use a new draft identifier.")
        writer.writerow(record)
    return out.getvalue()


def compare_labels(rows, raw):
    if len(raw) > 2_000_000:
        raise ValueError("Use a CSV smaller than 2 MB.")
    index = {tuple(row[k] for k in FIELDS[:4]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate item identifiers. Resolve before evaluation.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("Use the unmodified template headings.")
    known = {key[:2] for key in index}
    seen, results = set(), []
    pending = Counter()
    uncertain = stale = 0
    for line, label in enumerate(reader, 2):
        if None in label or None in label.values():
            raise ValueError(f"Row {line} has missing or extra columns.")
        key = tuple(label[k] for k in FIELDS[:4])
        if key in seen:
            raise ValueError(f"Row {line} is duplicated. Keep one label per item revision.")
        seen.add(key)
        if key not in index:
            if key[:2] in known:
                # The item was edited after the template was downloaded; its label
                # judged other content, so it is skipped rather than scored.
                stale += 1
                continue
            raise ValueError(f"Row {line} names an unknown item. Use a template from this library.")
        row = index[key]
        ref = label["reference"].strip().casefold()
        if not ref:
            continue
        if ref not in {"error", "supported", "uncertain"}:
            raise ValueError(f"Row {line} needs error, supported or uncertain.")
        if (label["reviewer"].strip().casefold() in row["excluded"]
                or not label["reviewer"].strip() or not label["evidence"].strip()):
            raise ValueError(f"Row {line} needs an independent reviewer and supporting evidence.")
        if ref == "uncertain":
            uncertain += 1
            continue
        if row["prediction"] is None:
            pending[ref] += 1
            continue
        predicted = row["prediction"]
        category = ("T" if predicted == (ref == "error") else "F") + ("P" if predicted else "N")
        results.append({"case_id": key[0], "item_id": key[1], "version": key[2],
                        "route": row["route"], "result": category})
    return results, pending, uncertain, stale


def defect_coverage(results, pending):
    """Return flagged, reviewed and all expert-confirmed defects across routes."""
    counts = Counter(row["result"] for row in results)
    reviewed = counts["TP"] + counts["FN"]
    return counts["TP"], reviewed, reviewed + pending["error"]


def metrics(results):
    """95% Wilson intervals, suppressed for shared cases (non-independent items)."""
    c = Counter(r["result"] for r in results)
    tp, fp, tn, fn = (c[k] for k in ("TP", "FP", "TN", "FN"))
    independent = len({r["case_id"] for r in results}) == len(results)
    for label, n, d in [("Accuracy", tp + tn, len(results)), ("Precision", tp, tp + fp),
                        ("Recall", tp, tp + fn), ("Specificity", tn, tn + fp)]:
        value, interval = None, None
        if d:
            value = n / d
            if independent:
                z = 1.95996398454
                center = n + z*z / 2
                span = z * math.sqrt(n * (1 - value) + z*z / 4)
                interval = (max(0, (center-span)/(d+z*z)), min(1, (center+span)/(d+z*z)))
        yield label, n, d, value, interval


def render(cases):
    import streamlit as st
    with st.expander("Validation accuracy and precision"):
        st.caption("Evaluate clinical error flags against independent expert judgments across the active library. "
                   "This measures item review, not learner performance or validity of exam scores.")
        rows = list(candidates(cases))
        complete = sum(r["prediction"] is not None for r in rows)
        st.write(f"Current blinded solve and comparison pairs · {complete} of {len(rows)} items")
        st.write("A flag means a key disagreement, unresolved comparison or material review finding. "
                 "A missing, failed or outdated pair is unscored. Only the latest pair per item counts.")
        st.caption("Recall uses completed reviews. Defect coverage includes confirmed defects without a result.")
        st.markdown("**Independent reference review**")
        st.write("Use a representative held-out set. Have independent clinicians review each version against "
                 "current guidance before seeing AI findings. Adjudicate disagreements. In the template, enter "
                 "error for a material clinical or key defect, supported for a defensible item, or uncertain. "
                 "Include reviewer ID and evidence source, date and section. Leave unreviewed rows blank.")
        try:
            st.download_button("Download reference template", template(rows), "item_validation.csv",
                               mime="text/csv", key="validation_reference_template")
        except ValueError as exc:
            st.warning(str(exc))
            return
        uploaded = st.file_uploader("Independent reference labels (CSV)", type=["csv"], key="validation_reference_csv")
        if uploaded is None:
            st.info("Accuracy and precision are unmeasured until independent labels are matched to reviews.")
            return
        if not st.checkbox("The reference labels were adjudicated independently of the AI findings.",
                           key="validation_independent_" + uploaded.file_id):
            return
        try:
            results, pending, uncertain, stale = compare_labels(rows, uploaded.getvalue())
        except UnicodeDecodeError:
            st.error("Save the file as UTF-8 CSV.")
            return
        except (ValueError, csv.Error) as exc:
            st.error(str(exc))
            return
        n = len(results)
        incomplete = sum(pending.values())
        st.write(f"Scored {n} of {len(rows)} · Missing model result {incomplete} · Uncertain reference {uncertain} · "
                 f"Unlabeled {len(rows)-n-incomplete-uncertain}")
        st.write(f"Missing model results by expert label: "
                 f"confirmed defects {pending['error']} · supported items {pending['supported']}.")
        flagged, reviewed, all_defects = defect_coverage(results, pending)
        if all_defects:
            st.write(f"Confirmed defects flagged: {flagged}/{all_defects} ({flagged/all_defects:.1%}) across all routes, "
                     f"including defects with no model result. Completed defect reviews: {reviewed}/{all_defects}.")
        if stale:
            st.warning(f"Skipped {stale} outdated row{'s' if stale != 1 else ''}: the item changed after the "
                       "template was downloaded. Download a new template and relabel those items.")
        if not results:
            st.warning("No scorable pairs. No accuracy estimate is available.")
            return
        st.caption("Precision measures confirmed defects among flags. Recall measures detected defects among "
                   "confirmed defects with a completed review. N/A means no denominator. Wilson 95% intervals assume independent "
                   "cases and are omitted for repeated cases. Review missing results for selection bias.")
        for route in sorted({r["route"] for r in results}):
            subset = [r for r in results if r["route"] == route]
            counts = Counter(r["result"] for r in subset)
            st.text("Solve → comparison · " + route)
            st.write(f"Detected errors {counts['TP']} · Missed errors {counts['FN']} · "
                     f"False alarms {counts['FP']} · Correct passes {counts['TN']}")
            table = [{"Metric": name, "Count": f"{num}/{den}",
                      "Estimate": "N/A" if p is None else f"{p:.1%}",
                      "95% interval": "—" if not ci else f"{ci[0]:.1%} – {ci[1]:.1%}"}
                     for name, num, den, p, ci in metrics(subset)]
            st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Review FN (missed defects) and FP (false alarms) first. No label changes a release decision.")
        st.dataframe(results, hide_index=True, width="stretch")
