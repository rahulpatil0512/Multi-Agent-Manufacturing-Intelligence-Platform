# Predictive Maintenance Guide for CNC Manufacturing Equipment

## Overview

Predictive maintenance (PdM) is the practice of monitoring machine condition in real time and
scheduling maintenance only when it is actually needed — not on a fixed calendar. This reduces
unplanned downtime by up to 30% and extends equipment life significantly.

## Key Machine Parameters and Their Normal Ranges

### Air Temperature
- Normal operating range: 295 K to 304 K (22°C to 31°C)
- Values below 295 K may indicate inadequate pre-heating
- Values above 304 K suggest ambient overheating or sensor drift

### Process Temperature
- Normal range: 306 K to 313 K (33°C to 40°C)
- The temperature differential (process - air) should be 8 K to 12 K
- A differential below 8 K strongly indicates heat dissipation problems
- A differential above 14 K suggests the machine is running hotter than expected

### Rotational Speed
- Safe operating range: 1168 RPM to 2860 RPM
- Below 1200 RPM: investigate motor load, belt tension, or power supply issues
- Above 2800 RPM: check for overspeed conditions and bearing wear

### Torque
- Expected range: 3.8 Nm to 76.6 Nm
- High torque (above 65 Nm) combined with low rotational speed is a classic sign of mechanical binding
- Low torque (below 10 Nm) at high speeds may indicate coupling slippage

### Tool Wear
- Replace tools at or before 200 minutes of cumulative wear
- WARNING threshold: 200 minutes
- CRITICAL threshold: 250 minutes
- Tools operated past 300 minutes have a 90% failure probability within 4 hours

## Failure Type Reference

### TWF — Tool Wear Failure
Tool wear failure occurs when a cutting tool has exceeded its service life.
Symptoms: decreased cutting precision, increased torque, surface finish degradation.
Prevention: monitor cumulative tool wear time and enforce replacement at 200 minutes.
Maintenance action: immediate tool replacement, inspect spindle for secondary damage.

### HDF — Heat Dissipation Failure
Occurs when the machine cannot adequately dissipate process heat.
Symptoms: process temperature rises faster than normal, temperature differential drops below 8 K.
Root causes: blocked coolant passages, degraded coolant, malfunctioning coolant pump, clogged filters.
Maintenance action: flush coolant system, replace coolant fluid, inspect pump impeller and filters.

### PWF — Power Failure
Power failure occurs when the power consumption deviates from expected levels.
Power is calculated as torque × rotational speed.
Symptoms: voltage fluctuations, motor controller faults, tripped breakers.
Root causes: electrical supply issues, motor winding degradation, drive unit faults.
Maintenance action: inspect motor windings, test drive unit, verify electrical supply quality.

### OSF — Overstrain Failure
Occurs when mechanical components are stressed beyond their design limits.
Calculated as: tool wear × torque exceeds the overstrain threshold.
Symptoms: vibration increase, unusual noise, thermal hotspots on mechanical components.
Root causes: incorrect feed rates, dull tools, material hardness exceeds specification.
Maintenance action: inspect gearbox, check spindle bearings, replace worn mechanical components.

### RNF — Random Failure
Random failures have no single identifiable cause. They follow a random distribution.
Probability: approximately 0.1% of all machine operations.
Cannot be reliably predicted — addressed through scheduled maintenance intervals.
Maintenance action: full inspection per standard maintenance checklist.

## Maintenance Decision Tree

1. Is failure probability > 75%? → CRITICAL: stop machine, immediate inspection
2. Is failure probability 50-75%? → HIGH: schedule maintenance within 4 hours
3. Is tool wear > 200 minutes? → Schedule tool replacement within next shift
4. Is temperature differential < 8 K? → Inspect cooling system before next shift
5. Is anomaly score < -0.5? → Investigate all sensor readings within 2 hours
6. Is failure probability < 25%? → Continue monitoring, follow standard schedule

## Scheduled Maintenance Intervals

- Every 8 hours: visual inspection, lubrication check
- Every 40 hours: tool wear measurement, coolant level and quality check
- Every 200 hours: full bearing inspection, belt tension, alignment check
- Every 1000 hours: major overhaul — replace seals, clean all coolant passages
