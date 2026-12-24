#!/bin/bash
set -eu
bash lab audit_smooth.py summary-long {short-trial-selected,short-trial-hfirm32,wrist-trial-selected,wrist-trial-hbase32,wrist-trial-hfirm32}-673811-100
bash lab audit_smooth.py rgb-summary rgb-{short-selected,wrist-hfirm32}-601572
bash lab audit_smooth.py pilot trial-selected-187601-20 short-trial-hfirm32-187601-20 wrist-trial-{selected,hbase32,hfirm32}-187601-20
