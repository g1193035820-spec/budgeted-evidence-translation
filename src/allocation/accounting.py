"""Audit the MT source units and timing components for replayed val24 policies."""


def marginal_probe(policy, role, en_bank, final_units, target):
    """English hop translations required by the selected feature extractor.

    A unit is identified within a question by paragraph, index and translation target.
    Reuse is allowed within a query, never across different targets.
    """
    if policy.startswith('pred_ra_'):
        hops = {role['pred_hop1'], role['pred_centered_hop1']}
    elif policy.startswith('pred_2hop_dyn'):
        hops = {role['pred_hop1']}
    elif policy.startswith('pred_ent_script_2hop'):
        hops = {role['pred_centered_hop1']}
    else:
        return 0, 0.0
    needed = {u for u in en_bank if u.split('.')[0] in hops}
    if target == 'en':
        needed.difference_update(final_units)
    src = sum(en_bank[u]['src'] for u in needed)
    ms = sum(en_bank[u]['ms'] for u in sorted(needed))
    return src, ms


def include_first_pass(first, second):
    """Return a new record and count the first pass once, including nested cascades."""
    if 'first_pass_ms' in second:
        return dict(second)
    base_ms = first['qa_ms']
    return dict(second, first_pass_ms=base_ms, total_ms=round(second['total_ms'] + base_ms, 3),
                qa_ms=round(second['qa_ms'] + base_ms, 3))


def extra_router_ms(policy, role):
    """Previously omitted components, using stored batch-amortized times."""
    if not policy.startswith('pred_ra_'):
        return 0.0
    extra = role['e5_ms_h2_orig'] + role['e5_ms_h2_dyn'] - 2 * role['e5_ms_static']
    if policy == 'pred_ra_sent_q':
        extra += role['e5_ms_titles'] + role['luar_ppl_ms']
        for suffix in ('orig', 'mt'):
            extra += role['ent_cent1_' + suffix]['ms'] + role['ent_h2_from_cent1_' + suffix]['e5_ms']
    return extra
