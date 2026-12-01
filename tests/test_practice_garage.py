"""A practice initializer applies once to the named garage and preserves disputed slots."""
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from solbreaker.garage import GarageStore
from solbreaker.practice_garage import _fill_empty, provision
from solbreaker.storage import AccountStore, account_access


class PracticeGarageTests(unittest.TestCase):
    def test_custom_supplies_keep_slots_and_are_not_duplicated(self):
        self.assertEqual(_fill_empty([None, 'c', None], ['a', 'b', 'c']), ['a', 'c', 'b'])
        self.assertEqual(_fill_empty(['a', 'custom', None], ['c', 'a', None], 2), ['a', 'custom', None])

    def test_scope_restart_and_later_manual_changes(self):
        with TemporaryDirectory() as folder:
            state = Path(folder)
            private = state / 'private'
            private.mkdir()
            (state / 'manifest.json').write_text(json.dumps({'game': '/fixture'}))
            descriptor = (bytes([1, 1]) + bytes(13)).hex()
            other = (bytes([1, 2]) + bytes(13)).hex()
            with closing(AccountStore(private)) as store:
                nickname = store.get(1).nickname
                with store.db:
                    store.db.execute('UPDATE accounts SET inventory=? WHERE id=1', (
                        json.dumps(dict(descriptor=descriptor, shells=[10, 4])),))
                garage = GarageStore(store)
                garage.ensure(1)
                garage.grant_vehicle(1, 513, {'descriptor': other, 'shells': [10, 4]})
                garage.select_vehicle(1, 2)
            def equip(service, account, vehicle, _):
                service.garage.set_loadout(account, vehicle['id'], 'consumables', ['kit', None, None],
                                           allowed_tags=['kit'], credits_cost=7)
                return {'inventory_id': vehicle['id']}
            with (patch('solbreaker.practice_garage.ProgressionService.resolve_type',
                        side_effect=lambda cd: SimpleNamespace(tier=10 if cd == 257 else 8)),
                  patch('solbreaker.practice_garage._plan', return_value=None),
                  patch('solbreaker.practice_garage._equip', side_effect=equip) as changes):
                with self.assertRaisesRegex(ValueError, 'nickname|driver'):
                    provision(state, 1, expected_nickname='another')
                with account_access(private), self.assertRaisesRegex(ValueError, 'in use'):
                    provision(state, 1)
                first = provision(state, 1, expected_nickname=nickname)
                self.assertEqual(first['equipped'], [{'inventory_id': 1}])
                self.assertEqual((first['selected_before'], first['selected_after']), (2, 2))
                self.assertEqual(first['credits_before'] - first['credits_after'], 7)
                with closing(AccountStore(private)) as store:
                    garage = GarageStore(store)
                    garage.set_loadout(1, 1, 'consumables', [None] * 3, allowed_tags=[])
                repeat = provision(state, 1)
                self.assertEqual(repeat['previously_completed'], 1)
                self.assertEqual(repeat['credits_before'], repeat['credits_after'])
                changes.assert_called_once()
                with closing(AccountStore(private)) as store:
                    self.assertEqual(GarageStore(store).loadout(1, 1)['consumables'], [None] * 3)


if __name__ == '__main__':
    unittest.main()
