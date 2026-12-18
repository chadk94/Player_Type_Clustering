"""Reconstruct the earlier rules for the historical preservation checks."""
import csv

from season_pipeline import ROOT, load_rules


def remove_approvals(rules, filename):
    with (ROOT / 'data/audit' / filename).open() as source:
        for row in csv.DictReader(source):
            side = row['Side'].upper()
            role = rules[side + '_CLUSTER_OVERRIDES'].pop(row['PLAYER_NAME'])
            if rules[side + '_CLUSTER_NAMES'][str(role)] != row['Applied']:
                raise ValueError(f"Approved assignment differs for {row['PLAYER_NAME']}")


def november_rules():
    rules = load_rules()
    remove_approvals(rules, 'roles_approved_2026-12-18.csv')
    remove_approvals(rules, 'roles_approved_2026-12-16.csv')
    remove_approvals(rules, 'roles_approved_2026-12-13.csv')
    return rules


def october_rules():
    rules = november_rules()
    remove_approvals(rules, 'provisional_roles_approved_2026-11-17.csv')
    return rules
