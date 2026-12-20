"""Default roster: six people per rally, substitutions and side switches between rallies."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.pipeline.analyzer.identity import IdentityMixin
from src.tracking.contact_author_runtime import photo_roster
from src.tracking.player_rally_roster import (
    METHOD, _confusable, apply_rally_roster, carry_membership, complete_lineups, court_intervals, playing_spans,
    split_sides)
from src.tracking.player_roster_discovery import RosterNotFound
from src.tracking.player_substitutions import player_lineup
from src.video.frame_rate_replay import resample_identity

FPS = 10.
LINE = ((0., 400.), (2000., 400.))
RALLIES = [{'start_frame': 100*i, 'end_frame': 100*i+59} for i in range(8)]


def scene(lineup, length=780, opponents=2, team=lambda person, near: 'b' if near else 'a', seed=1):
    """``lineup(frame)`` lists the near people; opponents stay across the net."""
    rng = np.random.default_rng(seed)
    looks, _ = np.linalg.qr(rng.normal(size=(64, 64)))
    annotations, vectors, truth = [], {}, {}
    for f in range(length):
        poses = []
        rows = [(p, 100+slot*250, 600, True) for slot, p in enumerate(lineup(f))]
        rows += [(40+k, 200+k*300, 350, False) for k in range(opponents)]
        for person, x, foot, near in rows:
            pose = {'id': person*100+f//200, 'team': team(person, near), 'bb': [x, foot-200, x+80, foot]}
            vectors[id(pose)] = (pose, looks[person]+rng.normal(scale=.02, size=64))
            truth[f, len(poses)] = person
            poses.append(pose)
        annotations.append({'f': f, 'poses': poses})
    return annotations, vectors, truth


def run(annotations, vectors, rallies=RALLIES, report=None, **options):
    report = {'team_id': 'observed_team', 'method': 'earlier'} if report is None else report
    return apply_rally_roster(annotations, report, vectors, rallies, FPS, LINE, **options)


def names(annotations, truth):
    """Every person must keep one ID and every ID one person."""
    result = {}
    for ann in annotations:
        used = [p['player_id'] for p in ann['poses'] if p.get('player_id')]
        assert len(used) == len(set(used))
        for index, pose in enumerate(ann['poses']):
            if pose.get('player_id'):
                result.setdefault(truth[ann['f'], index], set()).add(pose['player_id'])
    assert all(len(ids) == 1 for ids in result.values()), result
    single = {person: next(iter(ids)) for person, ids in result.items()}
    assert len(set(single.values())) == len(single)
    return single


def test_constant_lineup_gives_six_players_and_no_substitution():
    annotations, vectors, truth = scene(lambda f: range(6))
    report = run(annotations, vectors)
    assert names(annotations, truth) == {p: f'P{p+1}' for p in range(6)}
    assert report['method'] == METHOD and report['substitutions']['status'] == 'none_found'
    assert all(len(r['players']) == 6 for r in report['rally_lineup']['rallies'])
    assert report['assigned'] == 6*len(annotations) and report['coverage'] == 1
    assert player_lineup({'player_identity': report, 'fps': FPS, 'total_frames': 780}) == {}


def substituted(f):
    """Person 6 replaces person 0 in the break after the third rally."""
    return [6 if f >= 280 else 0, 1, 2, 3, 4, 5]


def test_substitution_is_the_difference_between_two_rallies():
    annotations, vectors, truth = scene(substituted)
    report = run(annotations, vectors)
    named = names(annotations, truth)
    assert named[6] == 'P7'
    event, = report['substitutions']['events']
    assert (event['player_in'], event['player_out']) == ('P7', named[0])
    assert 260 <= event['window'][0] <= event['window'][1] <= 300
    lineup = player_lineup({'player_identity': report, 'fps': FPS, 'total_frames': 780})
    assert lineup['P7']['role'] == 'substitute' and lineup[named[0]]['role'] == 'starter'
    for f in range(780):  # The lineup tab never shows seven, not even during the crossing.
        assert sum(any(a <= f <= b for a, b in p['intervals']) for p in lineup.values()) == 6
    # Contact authors need a reference photo of everybody.
    people = {p['player_id'] for p in photo_roster({'frames': annotations, 'player_identity': report})['players']}
    assert people == {f'P{n}' for n in range(1, 8)}


def test_side_switch_gives_new_people_and_no_substitutions():
    annotations, vectors, truth = scene(lambda f: range(6) if f < 380 else range(10, 16))
    report = run(annotations, vectors)
    named = names(annotations, truth)
    assert {named[p] for p in range(10, 16)} == {f'P{n}' for n in range(7, 13)}
    block = report['substitutions']
    assert block['events'] == [] and len(block['side_switches']) == 1
    assert block['side_switches'][0]['previous_rally_end'] == 359
    assert {p['source'] for p in block['players']} == {'side_switch'}
    lineup = player_lineup({'player_identity': report, 'fps': FPS, 'total_frames': 780})
    assert {p['role'] for p in lineup.values()} == {'starter'}
    for f in range(780):
        assert sum(any(a <= f <= b for a, b in p['intervals']) for p in lineup.values()) == 6


def test_opponents_and_wrong_earlier_ids_are_not_players():
    annotations, vectors, truth = scene(lambda f: range(6), opponents=3)
    for ann in annotations:  # The earlier pass named an opponent and pulled them to the roster side.
        ann['poses'][-1].update(player_id='P1', team='b', team_geometry='a')
    run(annotations, vectors)
    assert set(names(annotations, truth)) == set(range(6))


def test_missed_player_keeps_the_place_between_neighbouring_rallies():
    # Person 5 is not detected in the third and fourth rally.
    annotations, vectors, truth = scene(lambda f: range(5) if 200 <= f < 380 else range(6))
    report = run(annotations, vectors)
    assert report['substitutions']['events'] == [] and report['roster_size'] == 6
    assert [len(r['seen']) for r in report['rally_lineup']['rallies']][2:4] == [5, 5]
    assert all(len(r['players']) == 6 for r in report['rally_lineup']['rallies'])


def test_lineup_holes_are_filled_by_neighbours_and_never_exceed_the_limit():
    seen = [{0, 1, 4, 5}, {2, 3}, {0, 1, 2, 3, 4, 5}]
    assert complete_lineups(seen, [0]*3, [0]*6, 2) == seen
    assert complete_lineups([{0, 3}, {1, 2}], [0, 0], [0]*4, 2) == [{0, 1, 2, 3}]*2
    # Nobody crosses a side switch.
    assert complete_lineups([{0, 1}, {2, 3}], [0, 1], [0, 0, 1, 1], 6) == [{0, 1}, {2, 3}]


def test_court_intervals_cover_the_breaks_and_the_video_edges():
    spans = [(100, 200), (300, 400), (500, 600), (700, 800)]
    assert court_intervals({0, 1}, spans, 0, 999) == [[0, 499]]
    assert court_intervals({0, 2, 3}, spans, 0, 999) == [[0, 299], [401, 999]]


def test_short_rallies_are_ignored_and_overlaps_joined():
    rallies = [{'start_frame': 0, 'end_frame': 50}, {'start_frame': 40, 'end_frame': 90}, {'start_frame': 200, 'end_frame': 205}]
    assert playing_spans(rallies, FPS) == [(0, 90)]


def test_nothing_is_written_without_enough_rallies_or_people():
    for lineup, rallies in ((lambda f: range(6), RALLIES[:2]), (lambda f: range(4), RALLIES)):
        annotations, vectors, _ = scene(lineup)
        report = {'method': 'earlier'}
        with pytest.raises(RosterNotFound):
            run(annotations, vectors, rallies, report)
        assert report == {'method': 'earlier'}
        assert not any('player_id' in p for ann in annotations for p in ann['poses'])


def test_front_row_is_moved_to_the_roster_side_only_without_a_net_line():
    def team(person, near):
        return 'b' if near and person != 3 else 'a'

    annotations, vectors, truth = scene(lambda f: range(6), team=team)
    report = run(annotations, vectors, trust_sides=False)
    assert set(names(annotations, truth)) == set(range(6))
    assert report['rally_lineup']['corrected_sides'] == len(annotations)
    pose = annotations[0]['poses'][3]
    assert (pose['team'], pose['team_geometry'], pose['team_id']) == ('b', 'a', 'observed_team')
    assert len(annotations[0]['p']) == len(annotations[0]['poses'])
    # With a detected net line the saved side stands.
    own, _, _ = split_sides(scene(lambda f: range(6), length=1, team=team)[0], LINE)
    assert len(own[0]['players']) == 5


def test_membership_ids_are_translated_inside_one_lineup_period():
    box = {'team': 'b', 'bb': [0, 0, 1, 1]}
    annotations = [{'f': f, 'poses': [dict(box), dict(box)]} for f in range(20)]
    predictions = {f'{f}:0': {'player_id': 'P2' if f != 19 else None} for f in range(20)}
    previous = {f'{f}:0': 'P9' for f in range(19)} | {'19:1': 'P9', '5:1': 'P9'}
    intervals = {'P2': [[0, 19]]}
    assert carry_membership(annotations, predictions, previous, intervals, 'b') == {'19:1': 'P2'}
    assert carry_membership(annotations, predictions, previous, {'P2': [[0, 10]]}, 'b') == {}


def test_numbers_settle_look_alikes_but_never_name_a_stranger():
    annotations, vectors, truth = scene(lambda f: range(6))
    wearing = {0: '7', 1: '12'}
    reads = {f'{f}:{i}': {'number': wearing.get(person, '44' if person >= 40 else None), 'prob': .95}
             for (f, i), person in truth.items() if f % 5 == 0}
    blurred = [f for f in range(120, 150)]
    for f in blurred:  # Person 0 looks halfway between 0 and 1 for three seconds.
        pose, other = annotations[f]['poses'][0], annotations[f]['poses'][1]
        mix = vectors[id(pose)][1]/2+vectors[id(other)][1]/2
        vectors[id(pose)] = (pose, mix)
    report = run(annotations, vectors, reads=reads)
    assert report['jersey_numbers']['roster'] == {'P1': '7', 'P2': '12'}
    assert set(names(annotations, truth)) == set(range(6))
    assert _confusable('8', '18') and _confusable('7', '1') and not _confusable('7', '12')


def analyzer(**options):
    defaults = dict(enable_player_substitutions=True, player_identity_side='b', player_jersey_reads=None,
                    match_segments=(), team_identity_map=None, calibration=None)
    item = IdentityMixin()
    for key, value in {**defaults, **options}.items():
        setattr(item, key, value)
    return item


def test_pipeline_uses_rallies_and_reports_why_it_fell_back():
    calibration = SimpleNamespace(net_floor_left=LINE[0], net_floor_right=LINE[1], homography=None)

    def apply(item, rallies, skipped=None):
        annotations, vectors, _ = scene(substituted)
        stats = SimpleNamespace(frame_annotations=annotations, service_attempts=rallies, rallies=[],
                                player_identity={'status': 'completed', 'method': 'earlier'})
        item._identity_context = {'rally_lineup_skipped': skipped, 'vectors': vectors}
        item._apply_player_substitutions(stats, FPS)
        assert item._identity_context is None
        return stats.player_identity

    report = apply(analyzer(calibration=calibration), RALLIES)
    assert report['method'] == METHOD and len(report['substitutions']['events']) == 1
    for item, rallies, skipped, reason in (
            (analyzer(), RALLIES, None, 'no court divider'),
            (analyzer(calibration=calibration), RALLIES[:1], None, 'Only 1 rallies'),
            (analyzer(calibration=calibration), RALLIES, 'a confirmed roster was given', 'a confirmed roster')):
        report = apply(item, rallies, skipped)
        assert report['method'] == 'earlier' and report['rally_lineup']['status'] == 'not_used'
        assert report['rally_lineup']['reason'].startswith(reason)


def test_confirmed_rosters_and_mapped_side_switches_keep_the_old_roster():
    assert analyzer()._rally_lineup_skipped(None) is None
    assert analyzer()._rally_lineup_skipped('seed.json')
    assert analyzer(enable_player_substitutions=False)._rally_lineup_skipped(None)
    switch = {'start_frame': 500, 'end_frame': 900, 'team_identity_map': {'team_a': 'observed_team', 'team_b': 'opponent'}}
    identity = {'team_a': 'opponent', 'team_b': 'observed_team'}
    assert analyzer(match_segments=[switch], team_identity_map=identity)._rally_lineup_skipped(None)


def test_frame_rate_replay_retimes_lineups():
    annotations, vectors, _ = scene(substituted)
    report = run(annotations, vectors)
    report['seed'] = {'frame': 0, 'assignments': {}}
    report['gallery_keys'] = {pid: ['300:0', '301:0', '400:0'] for pid in report['gallery_keys']}
    result = resample_identity(report, 2, annotations[::2])
    old, new = report['substitutions'], result['substitutions']
    assert new['events'][0]['window'] == [-(-f//2) for f in old['events'][0]['window']]
    assert new['on_court']['P7'][0][0] == -(-old['on_court']['P7'][0][0]//2)
    assert new['players'][0]['reference_key'] in result['gallery_keys']['P7']
