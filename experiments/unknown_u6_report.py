"""U6: the table and the figures of the registered test (or of its rehearsal), from the saved scores.

    uv run python experiments/unknown_u6_test.py report [rehearsal]

A workflow whose calibration ends outside the physical range gives no finite dose: nothing is delivered and the
session scores 0 for it. Such sessions are found from the saved writing times (all 0), and every comparison is
also given without them. That second set of numbers was not registered: it is post hoc.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stats
from sessions import DRIFTS, EXTRA
from unknown_u6_test import EQUAL, FIGS, FULL, GRID, M7, NEW, NOMARK, OLD, OUT, PLAIN, PRIMARY, SEEDED, SHARE, SINGLE, WITHIN
from unknown_u6_time import per_layout

INK, GREY, ORANGE, BLUE, TEAL, PURPLE = "#222222", "#8a8a8a", "#d9822b", "#2b6cb0", "#1f9d8a", "#7b4fa3"
SHORT = {OLD: "first phase:\ngrid fit, mark\nper layout,\nfull method", PLAIN: "no networks:\nmarks together,\nphysics at the\nroute's time", NEW: "new workflow",
         FULL: "new, but\nfull method", EQUAL: "new, but\nphysics at the\nroute's time", SINGLE: "new, but\neach mark\nalone", GRID: "new, but\ngrid\ncalibration", NOMARK: "new, but\nno mark"}
COLOUR = {OLD: INK, PLAIN: GREY, NEW: BLUE, FULL: PURPLE, EQUAL: GREY, SINGLE: ORANGE, GRID: TEAL, NOMARK: ORANGE}
ARMS = (OLD, PLAIN, NEW, FULL, EQUAL, SINGLE, GRID, NOMARK)
SEEDS = range(len(M7["networks"]))


def scores(stage, label, kind):
    z = np.load(stage / f"{label} {kind}.npz")

    def get(arm, seed=0, what="iou"):
        key = f"{arm} | seed {seed} | {what}" if arm in SEEDED else f"{arm} | {what}"
        return z[key] if key in z.files else None
    get.families = z["families"]
    get.nothing = {name[: -len(" | time_us")]: np.flatnonzero((z[name] == 0).all(1)) for name in z.files if name.endswith(" | time_us")}  # per arm: sessions with nothing delivered
    return get


def lost(get, *arms):
    """Sessions in which one of these arms (any training seed) delivered nothing."""
    return sorted({int(i) for name, sessions in get.nothing.items() for i in sessions if any(name == a or name.startswith(a + " | seed") for a in arms)})


def over(values):
    """The mean over the training seeds that were run."""
    values = [v.mean() for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def report(stage):
    rehearsal = not stage.name.startswith("run")
    rows = json.loads((stage / "hypotheses.json").read_text())
    record, wide_record, far = (json.loads((stage / f"{k} record.json").read_text()) for k in ("sessions", "wide", "far"))
    get = {kind: scores(stage, "sessions", kind) for kind in (*DRIFTS, *EXTRA)}
    wide = scores(stage, "wide", PRIMARY)
    n, per = get[PRIMARY](OLD).shape
    clusters = np.repeat(np.arange(n), per)
    title = "the rehearsal on development sessions" if rehearsal else "the registered run on fresh sessions"
    posthoc = json.loads((stage / "posthoc.json").read_text()) if (stage / "posthoc.json").exists() else None

    def first_phase_error(kind):
        value = record[kind]["first_phase"]
        return f"{value:.3f}" if value == value or not posthoc else f"no number ({posthoc['first_phase_drift_error_without_them'][kind]:.3f} without session {', '.join(map(str, posthoc['sessions']))}, post hoc)"
    keep = lambda kind, *arms: np.isin(clusters, lost(get[kind], *arms), invert=True)  # layouts of the sessions in which these arms all delivered a dose
    every = {kind: lost(get[kind], *ARMS) for kind in DRIFTS}
    lines = [f"# U6: a writing session under unknown processes, {title}", "",
             f"{n} sessions of {per} layouts, written in a shuffled order; IoU of noisy prints, scored on the {record['share_scored']:.1%} of pixels away from every arm's mark; "
             "intervals are 95%, paired, resampling sessions.", "",
             "## The registered tests, in their order", "",
             "| Test | The sample moves | Claim | Bar | Arm minus reference, per training seed | Verdict | Post hoc: without the sessions in which either workflow delivered nothing |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        verdict = ("passes" if r["passed"] else "FAILS") + ("" if r["counts"] else " (descriptive: an earlier test failed)")
        more = "" if "within" not in r else (f"; fits within {WITHIN} of the first phase's: " + ", ".join(f"{w:.1%}" for w in r["within"]) + f" (needs {SHARE:.0%}); Newton steps "
                                             + ", ".join(f"{v:.1f}" for v in r["steps_network"]) + f" against {r['steps_grid']:.1f} from the grid")
        gone, pick = lost(get[r["moves"]], r["arm"], r["reference"]), keep(r["moves"], r["arm"], r["reference"])
        r["without"] = [stats.paired(get[r["moves"]](r["arm"], s).ravel()[pick], get[r["moves"]](r["reference"], s).ravel()[pick], clusters[pick]) for s in SEEDS] if gone else None
        post = "no such session" if not gone else f"without session{'s' if len(gone) > 1 else ''} {', '.join(map(str, gone))}: " + "; ".join(stats.cell(i) for i in r["without"])
        lines.append(f"| {r['test']} | {r['moves']} | {r['claim']} | lower end above {r['bar']:+.3f} | " + "; ".join(stats.cell(i) for i in r["intervals"]) + more + f" | {verdict} | {post} |")
    if any(every.values()):
        lines += ["", "**Sessions in which a workflow delivered nothing** (its calibration ended outside the physical range, so it had no finite dose; such a session scores 0 for that workflow):", ""]
        short = lambda name: SHORT[name.split(" | seed")[0]].replace("\n", " ")
        for kind in DRIFTS:
            who = {i: sorted({short(name) for name, sessions in get[kind].nothing.items() if i in sessions}) for i in every[kind]}
            lines += [f"- {kind}, session {i}: " + "; ".join(names) for i, names in who.items()]
    lines += ["", "## IoU of every arm", "", "Arms with a network are means over three training seeds, except the full-method arm outside `jump`, which ran one seed.", "",
              "| Arm | " + " | ".join(DRIFTS) + " | jump, marks counted as errors | wider ranges (jump) |", "|---|" + "---|" * (len(DRIFTS) + 2)]
    for arm in ARMS:
        cells = [f"{over([get[k](arm, s) for s in SEEDS]):.4f}" for k in DRIFTS]
        cells += [f"{over([get[PRIMARY](arm, s, 'mark_counted') for s in SEEDS]):.4f}", f"{over([wide(arm, s) for s in SEEDS]):.4f}"]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    if any(every.values()) or lost(wide, *ARMS):
        rest = lambda g, arm, pick: over([None if g(arm, s) is None else g(arm, s)[pick] for s in SEEDS])
        lines += ["", "Post hoc, the same without the sessions in which any workflow delivered nothing ("
                  + "; ".join(f"{k}: {', '.join(map(str, v))}" for k, v in {**every, "wider ranges": lost(wide, *ARMS)}.items() if v) + "):", "",
                  "| Arm | " + " | ".join(DRIFTS) + " | wider ranges (jump) |", "|---|" + "---|" * (len(DRIFTS) + 1)]
        for arm in ARMS:
            cells = [f"{rest(get[k], arm, np.isin(np.arange(n), every[k], invert=True)):.4f}" for k in DRIFTS]
            cells.append(f"{rest(wide, arm, np.isin(np.arange(len(wide(OLD))), lost(wide, *ARMS), invert=True)):.4f}")
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "## The new workflow against two others, however the sample moves (not tested; means over training seeds, the widest interval)", "",
              "| The sample moves | New minus the first phase's | New minus the workflow without networks |" + (" The same without the sessions in which one of the two delivered nothing (post hoc) |" if any(every.values()) else ""),
              "|---|---|---|" + ("---|" if any(every.values()) else "")]
    for kind in DRIFTS:
        cells = []
        for pick in [np.ones(len(clusters), bool)] + ([keep(kind, NEW, OLD, PLAIN)] if any(every.values()) else []):
            cells.append("; ".join(stats.cell(stats.over_seeds([stats.paired(get[kind](NEW, s).ravel()[pick], get[kind](other).ravel()[pick], clusters[pick]) for s in SEEDS])) for other in (OLD, PLAIN)))
        lines.append(f"| {kind} | " + cells[0].replace("; ", " | ") + " |" + (f" {cells[1]} |" if len(cells) > 1 else ""))
    seeds_of = lambda g, a, b, pick: stats.cell(stats.over_seeds([stats.paired(g(a, s).ravel()[pick], g(b, s).ravel()[pick], clusters[pick] if len(pick) == len(clusters) else wide_clusters[pick]) for s in SEEDS]))
    one_seed = lambda g, a, b, pick, cl: stats.cell(stats.paired(g(a, 0).ravel()[pick], g(b, 0).ravel()[pick], cl[pick]))
    whole, rest = np.ones(len(clusters), bool), keep(PRIMARY, NEW, OLD)
    wide_n = len(wide(OLD))
    wide_clusters = np.repeat(np.arange(wide_n), wide(OLD).shape[1])
    wide_all = np.ones(len(wide_clusters), bool)
    ahead = np.mean([get[PRIMARY](NEW, s) for s in SEEDS], 0).mean(1) - get[PRIMARY](OLD).mean(1)
    counted = lambda arm, pick: over([get[PRIMARY](arm, s, "mark_counted")[pick] for s in SEEDS])
    here_ = np.isin(np.arange(n), every[PRIMARY], invert=True)
    lines += ["", "## More comparisons (not tested)", "",
              f"- Jump, new minus the same without a mark: {seeds_of(get[PRIMARY], NEW, NOMARK, whole)}.",
              f"- Jump: the new workflow is ahead of the first phase's in {int((ahead > 0).sum())} of {n} sessions"
              + ("" if here_.all() else f" ({int((ahead[here_] > 0).sum())} of the other {int(here_.sum())})") + f"; the median difference per session is {np.median(ahead):+.4f}.",
              f"- Jump, with the mark counted as an error: new {counted(NEW, np.ones(n, bool)):.4f} against the first phase's {counted(OLD, np.ones(n, bool)):.4f}"
              + ("" if here_.all() else f"; without session {', '.join(map(str, every[PRIMARY]))}: {counted(NEW, here_):.4f} against {counted(OLD, here_):.4f}, "
                 + stats.cell(stats.over_seeds([stats.paired(get[PRIMARY](NEW, s, 'mark_counted').ravel()[rest], get[PRIMARY](OLD, what='mark_counted').ravel()[rest], clusters[rest]) for s in SEEDS]))) + ".",
              "- Independent, the new calibration and alignment with the full method minus the first phase's (one seed" + ("" if here_.all() else ", without the lost session") + "): "
              + one_seed(get["independent"], FULL, OLD, keep("independent", FULL, OLD), clusters) + ".",
              f"- Wider ranges ({wide_n} sessions, jump; sessions with nothing delivered: {lost(wide, *ARMS) or 'none'}): new minus the first phase's {seeds_of(wide, NEW, OLD, wide_all)}; minus each mark alone {seeds_of(wide, NEW, SINGLE, wide_all)}; "
              f"minus physics at the route's time {seeds_of(wide, NEW, EQUAL, wide_all)}; minus the grid's calibration {seeds_of(wide, NEW, GRID, wide_all)}; minus the full method (one seed) {one_seed(wide, NEW, FULL, wide_all, wide_clusters)}."]
    lines += ["", "## Two ways to move that the reading was not chosen on (one training seed, not tested)", "",
              "| The sample moves | New workflow | Each mark read alone | Difference | Drift error together / alone, pixels |", "|---|---|---|---|---|"]
    for kind in EXTRA:
        a, b = get[kind](NEW), get[kind](SINGLE)
        lines.append(f"| {kind} | {a.mean():.4f} | {b.mean():.4f} | {stats.cell(stats.paired(a.ravel(), b.ravel(), clusters))} | {record[kind]['together'][0]:.3f} / {record[kind]['alone'][0]:.3f} |")
    families, here = get[PRIMARY].families, np.isin(np.arange(n), every[PRIMARY], invert=True)
    lines += ["", "## By layout family (jump" + ("" if here.all() else f"; without session {', '.join(map(str, every[PRIMARY]))}, post hoc") + ")", "",
              "| Family | First phase | New workflow | New, full method |", "|---|---|---|---|"]
    for family in sorted(set(families.ravel().tolist())):
        pick = (families == family) & here[:, None]
        cell = lambda arm: f"{np.mean([get[PRIMARY](arm, s)[pick].mean() for s in (SEEDS if arm in SEEDED else [0])]):.4f}"
        lines.append(f"| {family} | {cell(OLD)} | {cell(NEW)} | {cell(FULL)} |")
    describe = lambda r: (f"{r['prints']} prints: Newton steps {r['steps_grid']:.1f} from the grid, {np.mean(r['steps_network']):.1f} from the network's proposal; the grid agreed with "
                          f"{np.mean(r['trusted']):.1%} of the proposals; fits not more than {WITHIN} above the first phase's: {np.mean(r['within_network']):.1%} (largest {max(r['largest_gap_network']):+.2f} above)")
    lines += ["", "## Calibration and alignment", "",
              f"- The designed ranges, {describe(record)}. The first phase's fit always runs 30 steps."
              + ("" if not posthoc else f" Without session {', '.join(map(str, posthoc['sessions']))}, whose fit from the grid used all 30 steps without converging: "
                                        f"{(record['steps_grid'] * record['prints'] - 30 * len(posthoc['sessions'])) / (record['prints'] - len(posthoc['sessions'])):.1f} steps from the grid."),
              f"- Ranges 30% wider, {describe(wide_record)}.",
              f"- Ranges twice as wide (calibration only), {describe(far)}.",
              "- Drift error in pixels (no mark / first phase's mark / new marks each alone / new marks together): "
              + "; ".join(f"{k}: {record[k]['no_mark']:.3f} / {first_phase_error(k)} / {np.mean(record[k]['alone']):.3f} / {np.mean(record[k]['together']):.3f}" for k in DRIFTS) + ".",
              f"- Writing time of the new workflow against the first phase's (jump): {over([get[PRIMARY](NEW, s, 'time_us') for s in SEEDS]):.0f} us against {get[PRIMARY](OLD, what='time_us').mean():.0f} us"
              + ("" if here.all() else f"; without session {', '.join(map(str, every[PRIMARY]))}, where the first phase wrote nothing: {over([get[PRIMARY](NEW, s, 'time_us')[here] for s in SEEDS]):.0f} us against "
                                       f"{get[PRIMARY](OLD, what='time_us')[here].mean():.0f} us") + "."]
    if posthoc:
        for i, fits in posthoc["fits"].items():
            first_fit, net = fits["from the grid, 30 steps (first phase, as in the run)"], [fits[f"network seed {seed}: the fit from it"] for seed in SEEDS]
            bounded = fits["from the grid, astigmatism kept inside (-1, 1)"]
            lines.append(f"- Post hoc, session {i} ({posthoc['hardware']}): the first phase's fit ends at an astigmatism of {first_fit['astigmatism']:+.3f} with a negative log posterior of {first_fit['negative_log_posterior']:.1f}, "
                         f"and a Newton step would still gain {first_fit['a_full_step_would_still_gain']:.0f}: it has not converged. The fits from the networks' proposals end at "
                         + ", ".join(f"{f['negative_log_posterior']:.1f}" for f in net) + f" in {', '.join(str(f['steps']) for f in net)} steps (astigmatism {net[0]['astigmatism']:+.3f}). "
                         f"From the grid with the astigmatism kept inside (-1, 1) the fit ends at {bounded['negative_log_posterior']:.1f}: the same optimum.")
        gone = len(posthoc["sessions"])
        lines.append(f"- The calibration criterion of T6 counts a fit that is not more than {WITHIN} above the first phase's; the run saved only that one-sided gap. In {gone} session{'s' if gone > 1 else ''} the fit from the "
                     f"network's start is far below the first phase's (above). If the other fits are within {WITHIN} on both sides, {record['prints'] - gone} of {record['prints']} agree two-sided "
                     f"({(record['prints'] - gone) / record['prints']:.1%}); that was not saved and is an inference.")
        for i, v in posthoc["first_phase_on_the_lost_sessions"].items():
            same, mended = v["with_the_unconverged_fit_in_its_equivalent_form"], v["with_the_bounded_fit"]
            lines.append(f"- Post hoc, session {i}: with its unconverged fit passed on in the equivalent form the planning model accepts (core {same['core']:.3f}, astigmatism {same['astigmatism']:+.3f}), the first phase's "
                         f"workflow scores {same['iou']:.3f} there; with the bounded fit it scores {mended['iou']:.3f} (both scored away from its own mark only). The new workflow scores {v['new_in_the_run']:.3f} in the run.")
    lines.append("")
    timing = OUT / "timing_cpu.json"
    if timing.exists():
        t = json.loads(timing.read_text())
        parts = per_layout(t["sessions"], (1, 5, t["layouts_per_session"]))
        names = ("first phase", "without networks", "new workflow")
        lines += [f"## Time per layout ({t['hardware']}; {len(t['sessions'])} development sessions; intervals resample sessions)", "",
                  "| Layouts in the session | First phase | Without networks | New workflow | First phase / new |", "|---|---|---|---|---|"]
        for length, by in parts.items():
            total = [sum(v) for v in by]
            ratio, low, high = stats.ratio_interval(total[2][None, :, None], total[0][None, :, None])  # one value per timed session
            lines.append(f"| {length} | {total[0].mean():.0f} ms | {total[1].mean():.0f} ms | {total[2].mean():.0f} ms | {ratio:.1f} [{low:.1f}, {high:.1f}] |")
        last = parts[t["layouts_per_session"]]
        lines += ["", f"In a session of {t['layouts_per_session']} layouts, per layout (calibration / alignment / planning): " +
                  "; ".join(f"{k} {v[0].mean():.0f} / {v[1].mean():.0f} / {v[2].mean():.0f} ms" for k, v in zip(names, last)) + ".",
                  "The first phase's workflow is timed with the compiled solver and with this phase's faster Newton step, both of which favour it.", ""]
    (stage / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    FIGS.mkdir(parents=True, exist_ok=True)
    prefix = "rehearsal_" if rehearsal else ""
    # 1: every workflow against the first phase's, however the sample moves (paired differences: sessions differ far more than workflows)
    shown = [a for a in ARMS if a not in (OLD, NOMARK)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained", sharey=True, sharex=True)
    for ax, kind in zip(axes, DRIFTS):
        base, pick = get[kind](OLD).ravel(), keep(kind, *ARMS)
        for j, arm in enumerate(shown):
            values = [v for v in (get[kind](arm, s) for s in (SEEDS if arm in SEEDED else [0])) if v is not None]
            for k, v in enumerate(values):
                m, lo, hi = stats.paired(v.ravel()[pick], base[pick], clusters[pick])
                ax.errorbar(m, j + (k - (len(values) - 1) / 2) * 0.2, xerr=[[m - lo], [hi - m]], fmt="o", color=COLOUR[arm], ms=4.5, capsize=2, mfc=COLOUR[arm] if arm == NEW else "white")
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(shown)), [SHORT[a].replace("\n", " ") for a in shown], fontsize=8)
        ax.set_title(f"the sample moves: {kind}", fontsize=10)
        ax.set_xlabel("IoU minus the first phase's workflow")
        ax.grid(alpha=0.3, axis="x")
    axes[0].invert_yaxis()
    pick = np.isin(np.arange(n), every[PRIMARY], invert=True)
    nomark = over([get[PRIMARY](NOMARK, s)[pick] for s in SEEDS]) - get[PRIMARY](OLD)[pick].mean()
    left_out = "" if not any(every.values()) else f"\npost hoc: without session {', '.join(map(str, every[PRIMARY]))}, in which three of the workflows delivered nothing"
    fig.suptitle(f"Unknown processes, {title}: every workflow against the first phase's (the line at 0)\n"
                 f"95% intervals over sessions, one point per training seed; without a mark the difference is {nomark:+.3f} on jump (not shown){left_out}", fontsize=10)
    fig.savefig(FIGS / f"{prefix}1_arms.png", dpi=110, facecolor="white")
    plt.close(fig)

    # 2: the registered tests
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    for j, r in enumerate(rows):
        colour, both = GREY if not r["counts"] else BLUE if r["passed"] else ORANGE, r["without"] is not None
        for k, (m, lo, hi) in enumerate(r["intervals"]):
            ax.errorbar(j + (k - 1) * 0.16 - 0.04 * both, m, yerr=[[m - lo], [hi - m]], fmt="o", color=colour, ms=4.5, capsize=2)
        for k, (m, lo, hi) in enumerate(r["without"] or []):
            ax.errorbar(j + (k - 1) * 0.16 + 0.04, m, yerr=[[m - lo], [hi - m]], fmt="o", color=colour, ms=4.5, capsize=2, mfc="white")
        ax.plot([j - 0.4, j + 0.4], [r["bar"], r["bar"]], color=INK, lw=1.4)
    ax.axhline(0, color=INK, lw=0.5, ls=":")
    ax.set_xticks(range(len(rows)), [f"{r['test']} ({r['moves']})\nnew minus\n" + SHORT[r["reference"]].replace("new, but\n", "") for r in rows], fontsize=7)
    ax.set_ylabel("difference in IoU")
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"The registered tests, {title}: the new workflow minus each reference, per training seed\n"
                 "thick line: the bar the interval's lower end must clear; blue passes, orange fails, grey no longer counts"
                 + ("\nhollow: post hoc, without the sessions in which one of the two workflows delivered nothing" if any(r["without"] for r in rows) else ""), fontsize=10)
    fig.savefig(FIGS / f"{prefix}2_tests.png", dpi=110, facecolor="white")
    plt.close(fig)

    # 3: what the new workflow gains along a session (differences, so that a layout's own difficulty drops out)
    fig, ax = plt.subplots(figsize=(8, 4.0), layout="constrained")
    pick = np.isin(np.arange(n), every[PRIMARY], invert=True)
    position, mine = np.arange(1, per + 1), np.mean([get[PRIMARY](NEW, s) for s in SEEDS], 0)[pick]
    for arm, colour, name in ((SINGLE, ORANGE, "new workflow minus the same with each mark read alone"), (OLD, INK, "new workflow minus the first phase's")):
        other = np.mean([get[PRIMARY](arm, s) for s in (SEEDS if arm in SEEDED else [0])], 0)[pick]
        m, lo, hi = np.array([stats.paired(mine[:, k], other[:, k], np.arange(len(mine))) for k in range(per)]).T
        ax.fill_between(position, lo, hi, color=colour, alpha=0.15, lw=0)
        ax.plot(position, m, "-o", color=colour, lw=2, ms=3.5, label=name)
    ax.axhline(0, color=INK, lw=0.5, ls=":")
    ax.set(xlabel="position of the layout in its session", ylabel="difference in IoU", xticks=position[::2])
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"Along a session (jump), {title}:\nmean over sessions and training seeds, 95% bands over sessions"
                 + ("" if pick.all() else f"\npost hoc: without session {', '.join(map(str, every[PRIMARY]))}"), fontsize=10)
    fig.savefig(FIGS / f"{prefix}3_along_a_session.png", dpi=110, facecolor="white")
    plt.close(fig)

    # 4: where a session's time goes
    if timing.exists():
        fig, axes = plt.subplots(1, len(parts), figsize=(12.5, 3.4), layout="constrained")
        for ax, (length, by) in zip(axes, parts.items()):
            left = np.zeros(len(by))
            for k, (step, colour) in enumerate((("calibration", GREY), ("alignment", ORANGE), ("planning", BLUE))):
                width = np.array([v[k].mean() for v in by])
                ax.barh(range(len(by)), width, left=left, color=colour, edgecolor="white", label=step if length == 1 else None)
                left += width
            for j, total in enumerate(left):
                ax.text(total, j, f" {total:.0f} ms", va="center", fontsize=8)
            ax.set_yticks(range(len(by)), names, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, left.max() * 1.25)
            ax.set_xlabel("ms per layout")
            ax.set_title(f"a session of {length} layout{'s' if length > 1 else ''}", fontsize=10)
            ax.grid(alpha=0.3, axis="x")
        axes[0].legend(fontsize=8, loc="lower right")
        fig.suptitle(f"What a session costs per layout, by step ({t['hardware']})", fontsize=10)
        fig.savefig(FIGS / "4_session_time.png", dpi=110, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    import sys
    report(OUT / ("rehearsal" if "rehearsal" in sys.argv[1:] else "run_rerun" if (OUT / "run_rerun").exists() else "run"))
