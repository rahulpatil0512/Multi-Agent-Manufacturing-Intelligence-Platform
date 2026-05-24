# Manufacturing Machine Specifications and Dataset Reference

## Machine Type Classification

The manufacturing facility operates three machine quality tiers:

### Type L — Low Quality Machines
- Larger tolerances in manufacturing
- Higher baseline variability in sensor readings
- Tool wear develops approximately 10% faster than Type M
- Recommended inspection interval: every 6 hours
- Temperature delta target: 8-10 K

### Type M — Medium Quality Machines
- Standard manufacturing tolerances
- Baseline reference for all normal operating ranges
- Most common machine type in the facility
- Recommended inspection interval: every 8 hours
- Temperature delta target: 9-11 K

### Type H — High Quality Machines
- Tightest manufacturing tolerances
- Most consistent sensor readings
- Lowest baseline failure rate
- Recommended inspection interval: every 12 hours
- Temperature delta target: 10-12 K

## Sensor Calibration Reference

All sensors are calibrated quarterly. Between calibrations, the following drift tolerances apply:

- Air Temperature Sensor: ± 0.5 K acceptable drift
- Process Temperature Sensor: ± 0.3 K acceptable drift
- Rotational Speed Encoder: ± 5 RPM acceptable error
- Torque Sensor: ± 0.5 Nm acceptable drift
- Tool Wear Counter: digital counter, no drift expected

If any sensor exceeds calibration tolerance, recalibrate before trusting predictions.

## Historical Failure Rate Statistics

Based on analysis of the AI4I 2020 dataset (10,000 machine operation records):

- Overall failure rate: 3.39% of operations
- TWF (Tool Wear Failure): 0.46% of operations — most preventable
- HDF (Heat Dissipation Failure): 1.15% of operations — second most common
- PWF (Power Failure): 0.95% of operations
- OSF (Overstrain Failure): 0.98% of operations
- RNF (Random Failure): 0.19% of operations — least preventable

Key finding: 97% of TWF failures are preceded by tool wear exceeding 200 minutes.
Key finding: 89% of HDF failures are preceded by temperature differential dropping below 9 K.
Key finding: Most OSF failures occur when torque × tool_wear product exceeds 11,000.

## Power Calculation Reference

Power = Torque (Nm) × Rotational Speed (RPM)

Expected power ranges by machine type:
- Type L: 2,000 – 60,000 (Nm × RPM units)
- Type M: 3,000 – 65,000
- Type H: 4,000 – 70,000

Power values outside these ranges should trigger investigation.

## Overstrain Threshold Formula

OSF risk is calculated using the product:
  overstrain_indicator = tool_wear_minutes × torque_Nm

Risk thresholds:
- Below 7,000: Normal operation
- 7,000 – 10,000: Elevated risk, monitor closely
- Above 10,000: High OSF risk, reduce load or replace tool
- Above 13,000: Critical OSF risk, stop machine

## Maintenance Cost Reference

Understanding cost helps prioritize actions:

| Intervention | Approximate Cost | Downtime |
|---|---|---|
| Tool replacement | Low (tool cost only) | 15-30 minutes |
| Coolant flush + replacement | Low-medium | 1-2 hours |
| Bearing replacement | Medium | 4-8 hours |
| Gearbox repair | High | 1-3 days |
| Motor replacement | High | 1-2 days |
| Unplanned production stop | Very High | Variable + scrap |

This table illustrates why early prediction is valuable: a $20 tool replacement prevents
a $5,000 unplanned production stoppage.

## Recommended Monitoring Frequencies

For real-time systems like this platform:

- CRITICAL risk machines: check every 1 minute
- HIGH risk machines: check every 5 minutes
- MEDIUM risk machines: check every 15 minutes
- LOW risk machines: check every 60 minutes
- Anomaly detected: increase frequency to every 2 minutes until resolved
