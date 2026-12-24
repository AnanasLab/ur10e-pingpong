"""Diagnostic only. Preserve joint limits and policy. Change the pre-IK Z request slew."""
import arm,sys,runpy,os
arm.Arm.rise=float(os.environ['Z_REQUEST'])
runpy.run_path('rally.py',run_name='__main__')
