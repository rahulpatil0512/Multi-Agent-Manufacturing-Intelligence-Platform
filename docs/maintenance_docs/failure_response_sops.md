# Standard Operating Procedures: Machine Failure Response

## SOP-001: Tool Wear Failure Response

**Trigger:** Tool wear exceeds 200 minutes OR TWF prediction confidence > 60%

**Step 1 — Immediate actions (0-5 minutes)**
- Stop the current machining cycle at the next safe stopping point
- Do NOT stop mid-cut on critical workpieces
- Activate the warning indicator on the HMI panel

**Step 2 — Tool removal (5-15 minutes)**
- Allow spindle to reach full stop (never reach in while spinning)
- Use proper tool removal procedure per machine manual
- Inspect tool for visible wear patterns:
  - Flank wear > 0.3 mm: normal wear, replace immediately
  - Crater wear on rake face: thermal wear, check coolant
  - Chipping or fracture: impact damage, inspect workpiece

**Step 3 — Tool replacement**
- Select new tool from tool crib — verify part number matches
- Inspect new tool for defects before installation
- Install using correct torque specification
- Run tool offset measurement cycle before resuming production

**Step 4 — Root cause check**
- If tool wore faster than expected: check feed rate settings, verify coolant flow
- Update tool life tracking log with actual wear time achieved

---

## SOP-002: Heat Dissipation Failure Response

**Trigger:** Temperature differential (process - air) drops below 8 K for more than 5 minutes

**Step 1 — Reduce machine load**
- Lower spindle speed by 20%
- Reduce feed rate by 30%
- Notify line supervisor immediately

**Step 2 — Coolant system inspection**
- Check coolant level in reservoir — minimum level is marked on tank
- Check coolant concentration using refractometer (target: 8-10%)
- Inspect coolant nozzles for blockage — use compressed air to clear

**Step 3 — Pump and filter check**
- Inspect coolant pump for cavitation noise (irregular bubbling sound)
- Check coolant filter — replace if differential pressure exceeds 0.5 bar
- Verify all coolant lines are connected and unkinked

**Step 4 — If coolant system is OK but temperature remains abnormal**
- Check ambient temperature — above 35°C requires additional ventilation
- Inspect machine enclosure panels — all must be closed during operation
- Call maintenance engineer if temperature does not normalize within 20 minutes

---

## SOP-003: Overstrain Failure Response

**Trigger:** OSF prediction confidence > 50% OR unusual vibration detected

**Step 1 — Immediate stop**
- Stop machine immediately using E-stop if vibration is severe
- For moderate overstrain predictions, complete current operation then stop
- Lock out / tag out the machine before any inspection

**Step 2 — Visual and tactile inspection**
- Inspect all belt drives for cracks, fraying, or glazing
- Check all visible fasteners for looseness
- Feel for unusual heat on gearbox housing (should not be hot to touch)
- Listen for knocking, grinding, or irregular sounds during manual rotation

**Step 3 — Bearing inspection**
- Rotate spindle by hand — should be smooth with no roughness
- If roughness detected: bearing replacement required
- Check lubrication points — under-lubrication accelerates bearing wear

**Step 4 — Mechanical alignment**
- Check spindle runout using dial indicator (max acceptable: 0.01 mm)
- Verify fixture alignment if workpiece-related overstrain is suspected

---

## SOP-004: Anomaly Response (Unknown Cause)

**Trigger:** Isolation Forest anomaly score < -0.3 (moderate or severe anomaly)

**Step 1 — Data collection**
- Record all sensor values at the time of anomaly
- Check if anomaly coincides with any operational change (new job, new tool, shift change)
- Review last 4 hours of operation log

**Step 2 — Comparison with baseline**
- Compare current readings with the last known good readings for this machine
- Identify which sensor deviates most from its expected range:
  - Air temperature deviation: check ambient conditions and sensor calibration
  - Process temperature deviation: follow SOP-002
  - Speed deviation: check drive unit and motor
  - Torque deviation: check mechanical load and tool condition
  - Tool wear spike: follow SOP-001

**Step 3 — Escalation criteria**
- If anomaly cannot be explained within 30 minutes: escalate to maintenance engineer
- If machine is producing out-of-tolerance parts: stop production immediately
- If anomaly recurs within 2 hours of resuming: mandatory full inspection

---

## Emergency Contact Escalation

| Situation | First Contact | Escalate After |
|-----------|--------------|----------------|
| Risk Level MEDIUM | Line Supervisor | 2 hours |
| Risk Level HIGH | Maintenance Engineer | 30 minutes |
| Risk Level CRITICAL | Plant Manager + Maintenance | Immediate |
| Multiple machines affected | All of the above | Immediate |
