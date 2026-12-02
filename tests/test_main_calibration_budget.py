import unittest,tempfile
from decimal import Decimal
from pathlib import Path
from floodeval.main_calibration_budget import BudgetLedger,BudgetStop
class CostTests(unittest.TestCase):
 def test_no_call_when_worst_case_crosses_cap(self):
  with tempfile.TemporaryDirectory() as d:
   b=BudgetLedger(Path(d));b.total=Decimal('29.8')
   with self.assertRaises(BudgetStop):b.reserve(Decimal('.3'),{'run':'test'})
   self.assertEqual(b.total,Decimal('29.8'))
 def test_actual_cost_not_estimate_and_cap_stops(self):
  with tempfile.TemporaryDirectory() as d:
   b=BudgetLedger(Path(d));p=b.reserve(Decimal('3'),{'run':'test'})
   b.complete(p,{'usage':{'cost':'.001','prompt_tokens':1,'completion_tokens':2}},1)
   self.assertEqual(b.total,Decimal('.001'))
   b.total=Decimal('30')
   with self.assertRaises(BudgetStop):b.reserve(Decimal('.001'),{})
 def test_unknown_cost_latches_stop(self):
  with tempfile.TemporaryDirectory() as d:
   b=BudgetLedger(Path(d));p=b.reserve(Decimal('1'),{})
   with self.assertRaises(BudgetStop):b.complete(p,{},1)
   with self.assertRaises(BudgetStop):b.reserve(Decimal('.01'),{})
 def test_negative_nan_cost_rejected(self):
  for cost in ('-1','NaN','Infinity'):
   with tempfile.TemporaryDirectory() as d:
    b=BudgetLedger(Path(d));p=b.reserve(Decimal('1'),{})
    with self.assertRaises(BudgetStop):b.complete(p,{'usage':{'cost':cost}},1)
