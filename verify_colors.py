import sys
sys.path.insert(0, r'c:\Users\HP\Eco_sort\backend')

# Test that CLASS_COLORS and CLASS_COLORS_HEX are importable
from backend.pipeline import CLASS_COLORS, CLASS_COLORS_HEX, EcoSortPipeline
print('CLASS_COLORS keys:', list(CLASS_COLORS.keys()))
print('CLASS_COLORS_HEX keys:', list(CLASS_COLORS_HEX.keys()))
# Verify every class has an entry
classes = ['Cardboard', 'Glass', 'Metal', 'Organic', 'Other', 'Paper', 'Plastic', 'Textile']
for c in classes:
    assert c in CLASS_COLORS, f'{c} missing from CLASS_COLORS'
    assert c in CLASS_COLORS_HEX, f'{c} missing from CLASS_COLORS_HEX'
print('All classes present in both dicts')
# Verify Uncertain/default
assert 'Uncertain' in CLASS_COLORS
assert 'default' in CLASS_COLORS_HEX
print('Uncertain/default present')
# Test .get() never fails
for c in classes + ['Uncertain', 'default']:
    color = CLASS_COLORS.get(c, (125, 175, 76))
    hexc = CLASS_COLORS_HEX.get(c, '#4CAF7D')
    print(f'  {c}: BGR={color}, hex={hexc}')
print('ALL CHECKS PASSED')