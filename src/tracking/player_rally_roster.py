"""Roster and substitutions from the lineup of every rally.

The people on court do not change while a rally is played. This pass uses that
rule directly instead of guessing the roster from whole-video presence:

1. Each rally gives up to six people of the selected side, clustered from all
   clean tracklets of that rally. Tracks whose feet are mostly on the other side
   of the net in that rally are opponents.
2. Rally people are linked over the video by appearance. Two people of one rally
   are different, unless they are (almost) never cleanly visible together and
   look alike; then they are one person split in two.
3. When nearly the whole lineup changes between two rallies, the teams switched
   sides. The roster follows the court side, so the new team gets new IDs.
4. A person seen in at least two rallies belongs to the roster. An empty slot is
   filled only by a person whose neighbouring rallies have them, up to six.
5. A substitution is the difference between two consecutive lineups. Everyone
   may hold their ID only between their own lineup changes.
6. Boxes are assigned by appearance against the roster and against galleries of
   opponents, one-to-one per frame. Optional jersey reads settle ambiguous boxes
   and reject contradictions; a number alone never gives an ID.

Everything is a model proposal (``label_source: model``, ``verified: false``).
Detections and events stay intact. Sides stay too, except without a detected net
line, where a named person is put on the roster side.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace

import numpy as np

from src.tracking.jersey_numbers import JerseyParameters, roster_numbers
from src.tracking.player_roster_discovery import (
    RosterDiscoveryParameters, RosterNotFound, _presence, _unit, assign_roster, cluster_people,
    merge_fragments, name_left_to_right, tracklet_chunks)
from src.tracking.player_substitutions import rally_spans

METHOD = 'rally_lineup_v1'


@dataclass(frozen=True)
class RallyRosterParameters:
    # Shorter rallies (an ace, a service fault) do not show the lineup.
    min_rally_seconds: float = 2.
    min_rallies: int = 3
    max_on_court: int = 6
    # Five-a-side happens in training; fewer people mean that detection failed.
    min_on_court: int = 5
    # Share of the rally's frames a person must be visible in.
    rally_presence_min: float = .25
    # A track belongs to the side where at least this share of its feet is.
    own_side_min: float = .5
    link_distance_max: float = .3
    split_covisible_max: float = .02
    confirm_rallies: int = 2
    # Side switch: at least switch_new_min people on both sides of the break
    # within switch_window rallies, at most switch_kept_max of them the same.
    switch_window: int = 4
    switch_new_min: int = 5
    switch_kept_max: int = 2
    # Opponents: side share around a box, similarity that marks a roster person.
    side_window_seconds: float = 3.
    opponent_similarity_max: float = .75
    opponent_min_tracklets: int = 3
    opponent_sample_step: int = 3
    # Jersey numbers.
    number_window_seconds: float = 3.
    number_margin: float = .1
    # Share of common boxes that translates an ID of the earlier pass.
    membership_agreement_min: float = .9

    def to_dict(self):
        return asdict(self)


DEFAULTS = RallyRosterParameters()


def playing_spans(rallies, fps, parameters=DEFAULTS):
    """Rallies long enough to show a lineup; overlapping records are one rally."""
    merged = []
    for start, end in rally_spans(rallies):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, z) for a, z in merged if (z-a+1)/fps >= parameters.min_rally_seconds]


def split_sides(annotations, line, side='b', trust_sides=True):
    """Observations of the selected side and of the other one, with current pose keys.

    A box of the selected team counts only when its feet, or the side measured
    before any identity correction, are there too, so a wrong earlier ID cannot
    pull an opponent in. ``trust_sides=False`` uses the feet alone: without a
    detected net line the saved side compares ankles with the calibrated centre
    line and puts front-row players of the near team across the net.
    Returns ``(own_frames, other_frames, track)``; ``track`` lists
    ``(frame, raw_id, own_side)`` of every box.
    """
    from src.tracking.player_identity_workflow import observations_from_annotations
    (xa, ya), (xb, yb) = line
    if abs(xb-xa) < 1e-6:
        raise RosterNotFound('The court divider is not a line across the image')
    feet, own = {}, {}
    for ann in annotations:
        for index, pose in enumerate(ann.get('poses') or []):
            box = pose['bb']
            near = box[3] > ya+(yb-ya)*((box[0]+box[2])/2-xa)/(xb-xa)
            key = f'{ann["f"]}:{index}'
            feet[key] = bool(near) == (side == 'b')
            team = pose.get('team') or ' '
            own[key] = (team[-1] == side and (feet[key] or (pose.get('team_geometry') or team)[-1] == side)
                        if trust_sides else feet[key])
    frames = observations_from_annotations(annotations, None)
    track = [(f['f'], o['raw_id'], feet[o['key']]) for f in frames for o in f['players']]
    mine = [{'f': f['f'], 'players': [o for o in f['players'] if own[o['key']]]} for f in frames]
    other = [{'f': f['f'], 'players': [o for o in f['players'] if not feet[o['key']]]} for f in frames]
    return mine, other, track


def _thin(items, limit):
    """At most ``limit`` items spread evenly over the list."""
    if len(items) <= limit:
        return list(items)
    return [items[i] for i in np.unique(np.linspace(0, len(items)-1, limit).round().astype(int))]


def _between(frames, numbers, start, end):
    return frames[bisect_left(numbers, start):bisect_right(numbers, end)]


def rally_people(frames, features, fps, spans, track, parameters=DEFAULTS,
                 discovery=RosterDiscoveryParameters()):
    """Lineup candidates of every rally and the tracklets of everybody else."""
    every = replace(discovery, max_chunks=10**9)
    numbers = [f['f'] for f in frames]
    starts = [a for a, _ in spans]
    feet = defaultdict(lambda: [0, 0])
    for f, raw, own_side in track:
        i = bisect_right(starts, f)-1
        if i >= 0 and f <= spans[i][1]:
            feet[i, raw][0] += own_side
            feet[i, raw][1] += 1
    people, others = [], []
    for i, (a, z) in enumerate(spans):
        chunks = []
        for chunk in tracklet_chunks(_between(frames, numbers, a, z), features, fps, every):
            own_feet, total = feet[i, chunk['raw']]
            (chunks if own_feet >= parameters.own_side_min*total else others).append(chunk)
        if not chunks:
            continue
        groups = sorted(merge_fragments(chunks, cluster_people(chunks, discovery), discovery),
                        key=lambda m: -_presence(chunks, m))
        lineup = [m for m in groups if _presence(chunks, m)/(z-a+1) >= parameters.rally_presence_min]
        lineup = lineup[:parameters.max_on_court]
        clean = []
        for members in lineup:
            views = [chunks[k] for k in members]
            clean.append({f for c in views for f in c['clean_frames']})
            people.append({'rally': i, 'chunks': views, 'clean': clean[-1], 'presence': _presence(chunks, members)})
        # With a full lineup, anybody seen together with all of them is extra.
        if len(lineup) == parameters.max_on_court:
            for members in groups:
                if members in lineup:
                    continue
                seen = {f for k in members for f in chunks[k]['clean_frames']}
                if all(len(seen & q) >= discovery.cannot_link_frames for q in clean):
                    others += [chunks[k] for k in members]
    return people, others


def link_people(people, segment, parameters=DEFAULTS):
    """Groups of rally people that are one person, inside one court-side segment."""
    count = len(people)
    if not count:
        return []
    # The mean of all pairwise similarities equals the product of the mean views.
    means = np.stack([np.mean([c['mean'] for c in p['chunks']], axis=0) for p in people]).astype(np.float64)
    total = 1.-means @ means.T
    size = np.ones(count)
    rally = np.asarray([p['rally'] for p in people])
    segments = np.asarray([segment[r] for r in rally])
    foreign = segments[:, None] != segments[None, :]
    forbidden = foreign | (rally[:, None] == rally[None, :])
    alive = np.ones(count, dtype=bool)
    groups = {i: [i] for i in range(count)}
    clean = {i: set(p['clean']) for i, p in enumerate(people)}

    def merge(i, j):
        total[i] += total[j]
        total[:, i] += total[:, j]
        size[i] += size[j]
        forbidden[i] |= forbidden[j]
        forbidden[:, i] = forbidden[i]
        alive[j] = False
        groups[i] += groups.pop(j)
        clean[i] |= clean.pop(j)

    def distances(blocked):
        value = total/np.outer(size, size)
        value[blocked | ~alive[:, None] | ~alive[None, :]] = np.inf
        np.fill_diagonal(value, np.inf)
        return value

    while True:
        value = distances(forbidden)
        i, j = np.unravel_index(int(np.argmin(value)), value.shape)
        if value[i, j] > parameters.link_distance_max:
            break
        merge(*sorted((int(i), int(j))))
    # One person split in two can fill two slots of the same rally.
    while True:
        value = distances(foreign)
        pairs = [(i, j) for i, j in np.argwhere(value <= parameters.link_distance_max).tolist() if i < j]
        for i, j in sorted(pairs, key=lambda pair: value[pair]):
            if len(clean[i] & clean[j]) <= parameters.split_covisible_max*min(len(clean[i]), len(clean[j])):
                merge(i, j)
                break
        else:
            return list(groups.values())


def find_side_switches(people, spans, parameters=DEFAULTS):
    """Link people and cut the video where the whole lineup changes.

    Returns ``(groups, segment per rally, cuts)``; a cut is the index of the
    first rally after the switch.
    """
    segment, cuts = [0]*len(spans), []
    while True:
        groups = link_people(people, segment, parameters)
        rallies = [{people[i]['rally'] for i in g} for g in groups]
        rallies = [r for r in rallies if len(r) >= parameters.confirm_rallies]
        found = []
        for b in range(2, len(spans)-1):
            if segment[b-1] != segment[b]:
                continue
            before = {r for r in range(max(0, b-parameters.switch_window), b) if segment[r] == segment[b]}
            after = {r for r in range(b, min(len(spans), b+parameters.switch_window)) if segment[r] == segment[b]}
            if len(before) < 2 or len(after) < 2:
                continue
            old = {k for k, r in enumerate(rallies) if r & before}
            new = {k for k, r in enumerate(rallies) if r & after}
            if (min(len(old), len(new)) >= parameters.switch_new_min
                    and len(old & new) <= parameters.switch_kept_max):
                found.append((len(old & new), -(spans[b][0]-spans[b-1][1]), b))
        if not found:
            return groups, segment, sorted(cuts)
        cut = min(found)[2]
        cuts.append(cut)
        segment = [s+(r >= cut) for r, s in enumerate(segment)]


def complete_lineups(seen, segments, segment, maximum):
    """Fill free places from neighbouring rallies; returns rallies per person.

    ``seen`` holds the rallies of every confirmed person, ``segments`` their
    court-side segment and ``segment`` the segment of every rally. The smallest
    hole is filled first; repeated until stable, so several misses in a row
    fill up too.
    """
    here = [set(r) for r in seen]
    last = len(segment)-1
    while True:
        options = []
        for r in range(len(segment)):
            if sum(r in rallies for rallies in here) >= maximum:
                continue
            first = r == 0 or segment[r-1] != segment[r]
            end = r == last or segment[r+1] != segment[r]
            for k, rallies in enumerate(here):
                if r in rallies or segments[k] != segment[r]:
                    continue
                before, after = [q for q in rallies if q < r], [q for q in rallies if q > r]
                if not (before or first) or not (after or end):
                    continue
                hole = (r-max(before) if before else 1)+(min(after)-r if after else 1)
                options.append((hole, -len(seen[k]), r, k))
        if not options:
            return here
        _, _, r, k = min(options)
        here[k].add(r)


def court_intervals(rallies, spans, first_frame, last_frame):
    """Frames a person may be on court: up to the nearest rallies without them."""
    runs = []
    for r in sorted(rallies):
        if runs and runs[-1][1] == r-1:
            runs[-1][1] = r
        else:
            runs.append([r, r])
    return [[int(first_frame if a == 0 else spans[a-1][1]+1),
             int(last_frame if z == len(spans)-1 else spans[z+1][0]-1)] for a, z in runs]


def discover_rally_roster(frames, features, fps, spans, track, parameters=DEFAULTS,
                          discovery=RosterDiscoveryParameters()):
    """Roster people with their rallies, the side switches and opponents' tracklets."""
    people, others = rally_people(frames, features, fps, spans, track, parameters, discovery)
    groups, segment, cuts = find_side_switches(people, spans, parameters)
    confirmed = [g for g in groups if len({people[i]['rally'] for i in g}) >= parameters.confirm_rallies]
    seen = [{people[i]['rally'] for i in g} for g in confirmed]
    here = complete_lineups(seen, [segment[min(r)] for r in seen], segment, parameters.max_on_court)
    size = [sum(r in rallies for rallies in here) for r in range(len(spans))]
    if np.median(size) < parameters.min_on_court:
        raise RosterNotFound(f'The median rally shows only {int(np.median(size))} players')
    roster = []
    for members, rallies, observed in zip(confirmed, here, seen):
        chunks = sorted((c for i in members for c in people[i]['chunks']), key=lambda c: c['start'])
        views = _thin(chunks, discovery.gallery_max_views)
        roster.append({'player_id': None, 'rallies': rallies, 'seen': observed, 'tracklets': len(chunks),
                       'segment': segment[min(rallies)],
                       'presence_frames': sum(people[i]['presence'] for i in members),
                       'first_frame': chunks[0]['start'], 'last_frame': max(c['end'] for c in chunks),
                       'gallery': np.stack([c['mean'] for c in views]),
                       'gallery_keys': [c['keys'][len(c['keys'])//2] for c in views],
                       'member_keys': {key for c in chunks for key in c['keys']}})
    return {'roster': roster, 'others': others, 'segment': segment, 'cuts': cuts}


def name_roster(frames, roster):
    """P1..Pn left to right for the first lineup, then the next numbers by entry."""
    starters = [p for p in roster if 0 in p['rallies']]
    if not starters:
        raise RosterNotFound('The first rally shows no confirmed player')
    later = sorted((p for p in roster if 0 not in p['rallies']), key=lambda p: (min(p['rallies']), p['first_frame']))
    seed = name_left_to_right(frames, starters)
    for number, person in enumerate(later, len(starters)+1):
        person['player_id'] = f'P{number}'
    roster.sort(key=lambda p: int(p['player_id'][1:]))
    return seed


def _side_share(frames, track, fps, parameters):
    """Share of own-side feet of the same raw track around every box."""
    rows = defaultdict(list)
    for f, raw, own_side in track:
        rows[raw].append((f, own_side))
    table = {raw: (np.array([f for f, _ in v]), np.r_[0, np.cumsum([own for _, own in v])])
             for raw, v in rows.items()}
    window = round(parameters.side_window_seconds*fps)
    share = {}
    for frame in frames:
        for obs in frame['players']:
            times, count = table[obs['raw_id']]
            low = np.searchsorted(times, frame['f']-window, 'left')
            high = np.searchsorted(times, frame['f']+window, 'right')
            share[obs['key']] = (count[high]-count[low])/max(1, high-low)
    return share


def _people_galleries(chunks, discovery, enough):
    """One gallery per distinct person among tracklets of people outside the roster."""
    chunks = _thin(chunks, discovery.max_chunks)
    if not chunks:
        return []
    return [np.stack([chunks[i]['mean'] for i in _thin(members, discovery.gallery_max_views)])
            for members in merge_fragments(chunks, cluster_people(chunks, discovery), discovery)
            if enough([chunks[i] for i in members])]


def _closeness(people, vector, views):
    """Mean similarity to the closest views of every roster person."""
    return {p['player_id']: float(np.sort(p['gallery'] @ vector)[-views:].mean()) for p in people}


def assign_rally_roster(frames, other_frames, features, fps, found, spans, track, intervals,
                        parameters=DEFAULTS, discovery=RosterDiscoveryParameters()):
    """IDs for every box of the side, with opponents as rivals.

    Returns ``(predictions, galleries)``. Galleries grow only from tracklets on
    own-side tracks where the rally views already named every box the same.
    """
    roster = found['roster']
    every = replace(discovery, max_chunks=10**9)

    def long_enough(members):
        return sum(len(c['clean_frames']) for c in members) >= fps*discovery.other_person_min_seconds

    rivals = _people_galleries(found['others'], discovery, long_enough)
    first = assign_roster(frames, features, fps, roster, discovery, cohort=rivals, active_intervals=intervals)
    share = _side_share(frames, track, fps, parameters)
    grown, far = defaultdict(list), []
    for chunk in tracklet_chunks(frames, features, fps, every):
        if np.mean([share[k] for k in chunk['keys']]) < parameters.own_side_min:
            far.append(chunk)
            continue
        names = {first[k]['player_id'] for k in chunk['keys']}
        if len(names) == 1 and None not in names:
            grown[names.pop()].append(chunk['mean'])
    people = []
    for person in roster:
        views = _thin(grown[person['player_id']], discovery.gallery_max_views)
        gallery = np.concatenate([person['gallery'], np.stack(views)]) if views else person['gallery']
        people.append(dict(person, gallery=gallery))

    far = [c for c in far if max(_closeness(people, c['mean'], discovery.gallery_top_views).values())
           < parameters.opponent_similarity_max]
    rivals += _people_galleries(far, discovery, long_enough)
    # People across the net during a rally are opponents for certain.
    numbers = [f['f'] for f in other_frames]
    if len(numbers) > 1 and np.median(np.diff(numbers)) <= 1:
        other_frames = [f for f in other_frames if f['f'] % parameters.opponent_sample_step == 0]
        numbers = [f['f'] for f in other_frames]
    across = [c for a, z in spans for c in tracklet_chunks(_between(other_frames, numbers, a, z), features, fps, every)]
    rivals += _people_galleries(across, discovery, lambda members: len(members) >= parameters.opponent_min_tracklets)
    return (assign_roster(frames, features, fps, people, discovery, cohort=rivals, active_intervals=intervals),
            {'people': people, 'rivals': rivals})


def _confusable(a, b):
    """The reader adds or loses a digit (8 and 18) and takes 7 for 1: no contradiction."""
    return (a == b or a.endswith(b) or b.endswith(a) or a.startswith(b) or b.startswith(a)
            or {a[-1], b[-1]} == {'1', '7'})


def apply_numbers(frames, features, fps, predictions, galleries, intervals, reads,
                  parameters=DEFAULTS, discovery=RosterDiscoveryParameters(), jersey=JerseyParameters()):
    """Jersey numbers as a constraint on appearance; returns ``(predictions, summary)``."""
    where = {o['key']: (f['f'], o) for f in frames for o in f['players']}
    reads = {k: r['number'] for k, r in reads.items()
             if k in where and r.get('number') and r.get('prob', 0.) >= jersey.min_prob}
    window = parameters.number_window_seconds*fps

    def voted(owner):
        rows = defaultdict(list)
        for key, number in reads.items():
            if owner(key) is not None:
                rows[owner(key)].append((where[key][0], number))
        result = {}
        for key, (frame, _) in where.items():
            votes = Counter(n for f, n in rows.get(owner(key), ()) if abs(f-frame) <= window)
            if votes:
                number, count = votes.most_common(1)[0]
                if count >= jersey.min_votes and count/sum(votes.values()) >= jersey.dominance:
                    result[key] = number
        return result

    def person(key):
        pid = predictions[key]['player_id']
        return (where[key][1]['raw_id'], pid) if pid else None

    # A raw track can jump to another player: only reads on boxes of the same ID
    # speak against that ID.
    of_track, of_person = voted(lambda key: where[key][1]['raw_id']), voted(person)
    evidence = {k: {'number': n, 'tracklet': f'{where[k][1]["raw_id"]}:{where[k][0]//round(10*fps)}'}
                for k, n in of_person.items()}
    numbers = {}
    for pid in intervals:  # One at a time: two players may wear the same number.
        numbers.update(roster_numbers(evidence, {k: pid for k in evidence if predictions[k]['player_id'] == pid}, jersey))
    # The reader answers 1 for plain shirts, so a lone 1 names nobody.
    numbers = {pid: n for pid, n in numbers.items() if n != '1'}
    people, rivals = galleries['people'], galleries['rivals']
    vetoed = {k for k, n in of_person.items() if predictions[k]['player_id'] in numbers
              and not _confusable(n, numbers[predictions[k]['player_id']])}
    result = dict(predictions)
    if vetoed:
        rest = [{'f': f['f'], 'players': [o for o in f['players'] if o['key'] not in vetoed]} for f in frames]
        second = assign_roster(rest, features, fps, people, discovery, cohort=rivals, active_intervals=intervals)
        result = {k: second.get(k) or dict(predictions[k], player_id=None, reason='jersey_conflict')
                  for k in predictions}
    used = defaultdict(set)
    for key, value in result.items():
        used[where[key][0]].add(value['player_id'])
    settled = 0
    for key, value in list(result.items()):
        if value['reason'] != 'ambiguous' or key not in of_track:
            continue
        frame = where[key][0]
        scores = _closeness(people, _unit(features[key]), discovery.gallery_top_views)
        for pid, number in numbers.items():
            if (number == of_track[key] and pid not in used[frame] and _active(frame, intervals[pid])
                    and scores[pid] >= discovery.similarity_min
                    and max(scores.values())-scores[pid] < parameters.number_margin):
                result[key] = dict(value, player_id=pid, reason='jersey_match')
                used[frame].add(pid)
                settled += 1
                break
    return result, {'enabled': True, 'roster': numbers, 'observations_with_number': len(of_track),
                    'vetoed_observations': len(vetoed), 'settled_observations': settled,
                    'label_source': 'model', 'verified': False}


def _active(frame, intervals):
    return any(a <= frame <= z for a, z in intervals)


def lineup_changes(roster, spans, cuts, predictions, fps):
    """Substitutions, unpaired lineup changes and side switches between rallies."""
    seen = defaultdict(list)
    for key, value in predictions.items():
        if value['player_id']:
            seen[value['player_id']].append(int(key.split(':', 1)[0]))
    seen = {pid: sorted(v) for pid, v in seen.items()}
    events, unpaired, switches = [], [], []
    for r in range(1, len(spans)):
        start, end = int(spans[r-1][1]), int(spans[r][0])
        before = [p['player_id'] for p in roster if r-1 in p['rallies']]
        after = [p['player_id'] for p in roster if r in p['rallies']]
        record = {'previous_rally_end': start, 'next_rally_start': end, 'label_source': 'model', 'verified': False}
        if r in cuts:
            frame = (start+end)//2
            switches.append({'frame': frame, 'time': round(frame/fps, 3), 'players_before': before,
                             'players_after': after, **record})
            continue
        # The last box of who leaves and the first box of who enters, inside the break.
        exits, entries = [], []
        for pid in before:
            if pid not in after:
                rows = seen.get(pid, [])
                i = bisect_right(rows, end)-1
                exits.append((rows[i] if i >= 0 and rows[i] >= start else start, pid))
        for pid in after:
            if pid not in before:
                rows = seen.get(pid, [])
                i = bisect_left(rows, start)
                entries.append((rows[i] if i < len(rows) and rows[i] <= end else end, pid))
        exits.sort()
        entries.sort()
        for (exit_frame, out_pid), (entry_frame, in_pid) in zip(exits, entries):
            low, high = sorted((exit_frame, entry_frame))
            frame = (low+high)//2
            events.append({'index': len(events)+1, 'player_in': in_pid, 'player_out': out_pid, 'frame': frame,
                           'time': round(frame/fps, 3), 'window': [low, high], 'exit_frame': exit_frame,
                           'entry_frame': entry_frame, 'rally_check': 'between_rallies', **record})
        pairs = min(len(exits), len(entries))
        unpaired += [{'player_id': pid, 'change': 'out', 'frame': f, **record} for f, pid in exits[pairs:]]
        unpaired += [{'player_id': pid, 'change': 'in', 'frame': f, **record} for f, pid in entries[pairs:]]
    return events, unpaired, switches


def lineup_intervals(roster, spans, events, unpaired, switches, first_frame, last_frame):
    """Like :func:`court_intervals`, but a break is split at the change itself.

    Both players may keep their IDs while they cross; the lineup shown to a user
    must not list them together.
    """
    moment = {}
    for item in [*events, *unpaired, *switches]:
        people = ({item.get('player_in'), item.get('player_out'), item.get('player_id')}
                  | set(item.get('players_before') or ()) | set(item.get('players_after') or ()))
        moment.update({(item['next_rally_start'], pid): item['frame'] for pid in people if pid})
    result = {}
    for person in roster:
        pid, runs = person['player_id'], []
        for r in sorted(person['rallies']):
            if r-1 in person['rallies']:
                runs[-1][1] = r
            else:
                runs.append([r, r])
        result[pid] = [[int(first_frame if a == 0 else moment[spans[a][0], pid]+1),
                        int(last_frame if z == len(spans)-1 else moment[spans[z+1][0], pid])] for a, z in runs]
    return result


def carry_membership(annotations, predictions, previous, intervals, side, parameters=DEFAULTS):
    """Keep IDs that team membership recovered on boxes this pass did not see.

    A blocker whose feet are drawn across the net is not a candidate here, but
    the earlier pass may have followed them there. Its ID is translated by the
    boxes both passes named, separately for every period with the same lineup.
    """
    bounds = sorted({a for runs in intervals.values() for a, _ in runs})
    votes = defaultdict(Counter)
    for key, value in predictions.items():
        if value['player_id'] and previous.get(key):
            votes[bisect_right(bounds, int(key.split(':', 1)[0])), previous[key]][value['player_id']] += 1
    names = {}
    for old, counter in votes.items():
        pid, count = counter.most_common(1)[0]
        if count >= parameters.membership_agreement_min*sum(counter.values()):
            names[old] = pid
    carried = {}
    for ann in annotations:
        frame = ann['f']
        keys = [f'{frame}:{i}' for i in range(len(ann.get('poses') or []))]
        used = {predictions[k]['player_id'] for k in keys if k in predictions}
        for key, pose in zip(keys, ann.get('poses') or []):
            if key in predictions or not previous.get(key) or (pose.get('team') or ' ')[-1] != side:
                continue
            pid = names.get((bisect_right(bounds, frame), previous[key]))
            if pid and pid not in used and _active(frame, intervals[pid]):
                carried[key] = pid
                used.add(pid)
    return carried


def apply_rally_roster(annotations, report, vectors, rallies, fps, line, *, side='b', trust_sides=True,
                       reads=None, parameters=DEFAULTS, discovery=RosterDiscoveryParameters()):
    """Replace the IDs on saved poses and the roster in ``report``, both in place.

    ``vectors`` maps ``id(pose)`` to ``(pose, embedding)``: pose indices change
    when the player cap drops a box, the pose objects do not. Raises
    ``RosterNotFound`` before anything is written when the rallies do not show
    a lineup; the caller then keeps the whole-video roster.
    """
    spans = playing_spans(rallies, fps, parameters)
    if len(spans) < parameters.min_rallies:
        raise RosterNotFound(f'Only {len(spans)} rallies long enough to show a lineup')
    frames, other_frames, track = split_sides(annotations, line, side, trust_sides)
    features, previous, poses = {}, {}, {}
    for ann in annotations:
        for index, pose in enumerate(ann.get('poses') or []):
            key = f'{ann["f"]}:{index}'
            poses[key] = pose
            previous[key] = pose.get('player_id')
            saved = vectors.get(id(pose))
            if saved is not None and saved[0] is pose:
                features[key] = saved[1]
    found = discover_rally_roster(frames, features, fps, spans, track, parameters, discovery)
    roster = found['roster']
    seed = name_roster(frames, roster)
    first_frame, last_frame = annotations[0]['f'], annotations[-1]['f']
    intervals = {p['player_id']: court_intervals(p['rallies'], spans, first_frame, last_frame) for p in roster}
    predictions, galleries = assign_rally_roster(frames, other_frames, features, fps, found, spans, track, intervals,
                                                 parameters, discovery)
    numbers = None
    if reads:
        predictions, numbers = apply_numbers(frames, features, fps, predictions, galleries, intervals, reads,
                                             parameters, discovery)
    events, unpaired, switches = lineup_changes(roster, spans, found['cuts'], predictions, fps)

    carried = carry_membership(annotations, predictions, previous, intervals, side, parameters)
    outside = {'player_id': None, 'reason': 'other_side', 'cost': None, 'label_source': 'model', 'verified': False}
    counts = Counter()
    for key, pose in poses.items():
        value = predictions.get(key)
        if key in carried:
            value = dict(outside, player_id=carried[key], reason='roster_membership')
        elif value is None:
            if 'player_id' not in pose:
                continue
            value = outside
        pose['player_id'] = value['player_id']
        pose['identity'] = {'method': METHOD, **{k: v for k, v in value.items() if k != 'player_id'}}
        if value['player_id']:
            counts[value['player_id']] += 1
    corrected = 0 if trust_sides else _correct_sides(annotations, side, report.get('team_id'))

    gallery_keys = {}
    for person in roster:
        pid = person['player_id']
        gallery_keys[pid] = ([k for k in person['gallery_keys'] if poses[k].get('player_id') == pid]
                             or person['gallery_keys'])
    starters = set(seed['assignments'].values())
    observed = sum((p.get('team') or ' ')[-1] == side for p in poses.values())
    initial = {k: report.pop(k) for k in ('method', 'status', 'roster_discovery', 'tracklet_consistency', 'reason')
               if k in report}
    report.update({
        'enabled': True, 'status': 'completed', 'method': METHOD, 'side': side, 'roster_size': len(roster),
        'max_on_court': parameters.max_on_court, 'seed': seed, 'gallery_keys': gallery_keys,
        'parameters': {**discovery.to_dict(), **parameters.to_dict()}, 'observations': observed,
        'assigned': sum(counts.values()), 'coverage': sum(counts.values())/max(observed, 1),
        'person_observations': dict(counts), 'initial_pass': initial,
        'rally_lineup': {
            'status': 'completed',
            'rallies': [{'start_frame': int(a), 'end_frame': int(z),
                         'players': [p['player_id'] for p in roster if r in p['rallies']],
                         'seen': [p['player_id'] for p in roster if r in p['seen']]}
                        for r, (a, z) in enumerate(spans)],
            'players': [{k: p[k] for k in ('player_id', 'presence_frames', 'tracklets', 'first_frame', 'last_frame')}
                        for p in roster],
            'opponent_galleries': len(galleries['rivals']), 'carried_by_membership': len(carried),
            'divider': 'net_floor_line' if trust_sides else 'court_midline', 'corrected_sides': corrected,
            'label_source': 'model', 'verified': False},
        'label_source': 'model', 'verified': False, 'contact_attribution': False,
        'scope': 'one court side; lineups come from rallies; after a side switch the roster follows the court side, '
                 'so the people who come there get new IDs'})
    if numbers is not None:
        report['jersey_numbers'] = numbers
    changed = bool(events or unpaired or switches)
    report['substitutions'] = {
        'method': METHOD, 'status': 'completed' if changed else 'none_found', 'rally_spans': len(spans),
        'events': events, 'unpaired_changes': unpaired, 'side_switches': switches, 'rejected': [],
        'players': [{'player_id': p['player_id'],
                     'reference_key': gallery_keys[p['player_id']][len(gallery_keys[p['player_id']])//2],
                     'presence_frames': p['presence_frames'], 'tracklets': p['tracklets'],
                     'first_frame': p['first_frame'], 'last_frame': p['last_frame'],
                     'source': 'side_switch' if _enters_with_switch(p, found['cuts']) else 'automatic_substitute',
                     'label_source': 'model', 'verified': False}
                    for p in roster if p['player_id'] not in starters],
        # 'on_court' allows both players while they cross; 'lineup' never lists them together.
        'on_court': intervals if changed else {},
        'lineup': lineup_intervals(roster, spans, events, unpaired, switches, first_frame, last_frame) if changed else {},
        'label_source': 'model', 'verified': False}
    return report


def _correct_sides(annotations, side, team_id):
    """Put named people on the roster side; the measured side stays in ``team_geometry``."""
    from src.tracking.player_team_membership import _centres, sync_centres
    corrected = 0
    for ann in annotations:
        wrong = [p for p in ann.get('poses') or [] if p.get('player_id') and (p.get('team') or ' ')[-1] != side]
        if not wrong:
            continue
        points = _centres(ann)
        for pose in wrong:
            pose.setdefault('team_geometry', pose.get('team'))
            pose['team'] = side
            pose['team_source'] = 'roster_membership'
            if team_id:
                pose['team_id'] = team_id
        sync_centres(ann, points)
        corrected += len(wrong)
    return corrected


def _enters_with_switch(person, cuts):
    return min(person['rallies']) in cuts
