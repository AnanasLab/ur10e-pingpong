from unittest.mock import patch
from contextlib import nullcontext
import stand as s
row=dict(q=s.Q,v=s.np.zeros(6),running=False)
for response in ['', 'GO']:
    with patch.object(s,'exclusive',nullcontext),patch.object(s,'still',return_value=row),patch.object(s,'opening',return_value=(175,row)),patch.object(s,'connect',side_effect=AssertionError),patch.object(s,'execute') as mock,patch.object(s.sys.stdin,'isatty',return_value=True),patch('builtins.input',return_value=response),patch.object(s.sys,'argv',['test','dry-stroke','4']):
        s.main()
        assert mock.call_count==int(response=='GO')
