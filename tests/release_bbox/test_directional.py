import unittest
from sculptor.release_bbox.agent.directional import schema,apply
class Tests(unittest.TestCase):
 def test_movement_maps_full_frame(self):
  s=schema(1);s['edge_adjustments']['left'].update(direction='left',distance_grid_units=.5);s['edge_adjustments']['bottom'].update(direction='down',distance_grid_units=1)
  self.assertEqual(apply(s,[50,50,100,100],256,256,16,1),[42,50,100,116])
 def test_accept_requires_stay(self):
  s=schema(1);s['action']='accept';s['edge_adjustments']['left'].update(direction='left',distance_grid_units=1)
  with self.assertRaises(ValueError):apply(s,[50,50,100,100],256,256,16,1)
 def test_outside_not_clamped(self):
  s=schema(1);s['edge_adjustments']['left'].update(direction='left',distance_grid_units=8)
  with self.assertRaises(ValueError):apply(s,[50,50,100,100],256,256,16,1)
 def test_wrong_axis(self):
  s=schema(1);s['edge_adjustments']['top'].update(direction='left',distance_grid_units=1)
  with self.assertRaises(ValueError):apply(s,[50,50,100,100],256,256,16,1)
