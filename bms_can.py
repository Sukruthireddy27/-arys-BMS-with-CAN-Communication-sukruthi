"""
BMS + CAN Bus Simulation (2s2p pack)
Filename: bms_can_simulation.py
Produces:
 - time-series plots: cell voltages, pack SOC, cell temps
 - CAN log CSV: can_log.csv
 - Simulation logs: sim_log.csv

Requirements: numpy, matplotlib, pandas
Run: python bms_can_simulation.py

This is a self-contained simulator that models 2s2p pack (4 cells), SOC via coulomb counting + voltage lookup,
cell thermal model, basic balancing, fault detection, simulated CAN messages and a simple VCU receiver.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math
import csv
from datetime import datetime

# ------- Configuration -------
SIM_DT = 1.0              # seconds per timestep
SIM_TIME = 600            # total seconds to simulate (10 minutes)
NUM_CELLS = 4             # 2s2p -> 4 cells
CELL_CAP_AH = 2.5         # 2.5 Ah cells
CELL_R_INTERNAL = 0.05    # internal resistance (ohm)
CELL_NOM_V = 3.7
CELL_MAX_V = 4.2
CELL_MIN_V = 2.8
THERMAL_CAP = 500.0      # J/°C, simplified
THERMAL_RES = 1.0        # °C/W to ambient
AMBIENT_T = 25.0
BALANCE_THRESHOLD_V = 0.01  # V, above which balancing will act
BALANCE_DISCHARGE_CURRENT = 0.2  # A bleed when balancing

# CAN definitions (simulated messages)
CAN_ID_CELL_VOLTAGE = 0x100
CAN_ID_CELL_TEMP = 0x101
CAN_ID_SOC_STATUS = 0x200
CAN_ID_FAULT = 0x300

# Fault thresholds
OVERVOLTAGE_V = CELL_MAX_V
UNDERVOLTAGE_V = CELL_MIN_V
OVERTEMP_C = 60.0
UNDERTEMP_C = -20.0
OVERCURRENT_A = 10.0  # pack level

# Initial cell states
class Cell:
    def __init__(self, idx):
        self.idx = idx
        # give small initial imbalance
        self.voltage = CELL_NOM_V + np.random.uniform(-0.02, 0.02)
        # estimate SOC from open-circuit relation (rough)
        self.soc = self.voltage_to_soc(self.voltage)
        self.current = 0.0
        self.temp = AMBIENT_T + np.random.uniform(-1.0, 1.0)
        self.capacity_ah = CELL_CAP_AH
        self.r_internal = CELL_R_INTERNAL
        self.coulomb_integral = self.soc * self.capacity_ah * 3600.0  # in coulombs

    def voltage_to_soc(self, v):
        # simple linear approx between min and max
        soc = (v - CELL_MIN_V) / (CELL_MAX_V - CELL_MIN_V)
        return max(0.0, min(1.0, soc))

    def soc_to_ocv(self, soc):
        # inverse of voltage_to_soc
        return CELL_MIN_V + soc * (CELL_MAX_V - CELL_MIN_V)

    def update_from_current(self, i, dt):
        # coulomb counting
        dq = -i * dt  # current positive = discharging cell; coulomb decreases
        self.coulomb_integral += dq
        # clamp
        max_coulombs = self.capacity_ah * 3600.0
        self.coulomb_integral = max(0.0, min(max_coulombs, self.coulomb_integral))
        self.soc = self.coulomb_integral / max_coulombs
        # simple voltage model: OCV minus i*r
        ocv = self.soc_to_ocv(self.soc)
        self.voltage = ocv - i * self.r_internal
        # temperature update: Joule heating
        power_loss = (i**2) * self.r_internal
        # simple thermal RC
        dT = (power_loss - (self.temp - AMBIENT_T) / THERMAL_RES) * (dt / THERMAL_CAP)
        self.temp += dT
        self.current = i

# Pack structure: series groups of parallel cells
class Pack:
    def __init__(self):
        # 2s2p: cells arranged as [P0,P1] in parallel -> group0, [P2,P3] -> group1, then series
        self.cells = [Cell(i) for i in range(NUM_CELLS)]
        self.shutdown = False
        self.cooling_on = False
        self.balancing = [False]*NUM_CELLS
        self.time = 0.0

    def measure_pack_voltage(self):
        # group voltages: average of parallel cells in each series group
        group0_v = (self.cells[0].voltage + self.cells[1].voltage) / 2.0
        group1_v = (self.cells[2].voltage + self.cells[3].voltage) / 2.0
        return group0_v + group1_v

    def pack_soc(self):
        # average SOC across all cells
        return sum(c.soc for c in self.cells)/NUM_CELLS

    def apply_charge_discharge_current(self, i_pack, dt):
        # i_pack positive = discharge from pack (current out), splits to parallel cells
        # each parallel branch gets half current
        i_per_cell = i_pack / 2.0  # since 2 parallel cells per series group
        # for simplicity, we assume both series groups carry same current
        for c in self.cells:
            c.update_from_current(i_per_cell, dt)

    def detect_faults(self):
        faults = []
        # voltage
        for c in self.cells:
            if c.voltage >= OVERVOLTAGE_V:
                faults.append(("OVERVOLTAGE", c.idx, c.voltage))
            if c.voltage <= UNDERVOLTAGE_V:
                faults.append(("UNDERVOLTAGE", c.idx, c.voltage))
            if c.temp >= OVERTEMP_C:
                faults.append(("OVERTEMP", c.idx, c.temp))
            if c.temp <= UNDERTEMP_C:
                faults.append(("UNDERTEMP", c.idx, c.temp))
        # simple overcurrent check (pack-level)
        # here we don't have per-cell external current sensors; external current is modeled in loop
        return faults

    def step_balancing(self, dt):
        # simple passive balancing: bleed highest-voltage cells down by small current
        # find cell with max voltage and bleed if difference > threshold
        voltages = [c.voltage for c in self.cells]
        v_max = max(voltages)
        for c in self.cells:
            if v_max - c.voltage > BALANCE_THRESHOLD_V:
                # c is low, do nothing
                self.balancing[c.idx] = False
            else:
                # if c is near max, discharge bleed
                if v_max - c.voltage < 0.005 and (v_max - min(voltages)) > BALANCE_THRESHOLD_V:
                    # enable bleed
                    bleed = BALANCE_DISCHARGE_CURRENT
                    c.update_from_current(bleed, dt)  # bleed current is a small discharge
                    self.balancing[c.idx] = True
                else:
                    self.balancing[c.idx] = False

    def step_cooling(self):
        # simple: turn cooling on if any cell > 45C
        self.cooling_on = any(c.temp > 45.0 for c in self.cells)
        if self.cooling_on:
            # remove additional thermal energy (force temps toward ambient)
            for c in self.cells:
                # subtract a cooling term
                c.temp -= 0.1

# Simulated CAN bus: we will write frames to a CSV log and also pass frames to a VCU receiver function
class SimCAN:
    def __init__(self, filename='can_log.csv'):
        self.filename = filename
        with open(self.filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp','id','data'])

    def send(self, can_id, data_bytes):
        ts = datetime.utcnow().isoformat()
        with open(self.filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([ts, hex(can_id), data_bytes.hex()])
        # also call VCU receiver for immediate decode
        vcu_receive(can_id, data_bytes, ts)

# Simple VCU receiver decoder (prints decoded messages)
def vcu_receive(can_id, data_bytes, ts):
    # decode based on our simple scheme
    if can_id == CAN_ID_CELL_VOLTAGE:
        # bytes: 4 unsigned 16-bit voltages in mV
        vals = []
        for i in range(0,8,2):
            v_mV = int.from_bytes(data_bytes[i:i+2], byteorder='big', signed=False)
            vals.append(v_mV/1000.0)
        print(f"{ts} VCU: CELL_VOLTAGE -> {vals}")
    elif can_id == CAN_ID_CELL_TEMP:
        # four int8 temps
        vals = [int.from_bytes(data_bytes[i:i+1], byteorder='big', signed=True) for i in range(4)]
        print(f"{ts} VCU: CELL_TEMP -> {vals}")
    elif can_id == CAN_ID_SOC_STATUS:
        soc_pct = int.from_bytes(data_bytes[0:2], byteorder='big')/100.0
        pack_v_mV = int.from_bytes(data_bytes[2:6], byteorder='big')
        print(f"{ts} VCU: SOC {soc_pct:.2f}% PackV {pack_v_mV/1000.0:.3f}V")
    elif can_id == CAN_ID_FAULT:
        code = data_bytes[0]
        desc = data_bytes[1:].decode(errors='ignore')
        print(f"{ts} VCU: FAULT code={code} desc={desc}")
    else:
        print(f"{ts} VCU: Unknown ID {hex(can_id)} data {data_bytes.hex()}")

# Helpers to pack CAN data
def pack_cell_voltages(cells):
    # return 8 bytes: four uint16 in mV
    b = bytearray()
    for c in cells:
        v_mV = int(round(c.voltage*1000.0))
        b += v_mV.to_bytes(2, byteorder='big', signed=False)
    return bytes(b)

def pack_cell_temps(cells):
    # 4 bytes signed temps
    b = bytearray()
    for c in cells:
        t = int(round(c.temp))
        b += (t & 0xff).to_bytes(1, byteorder='big', signed=False)
    return bytes(b)

def pack_soc_status(pack):
    soc_pct = int(round(pack.pack_soc()*100.0*100))  # scaled by 100 (two decimals)
    pack_v_mV = int(round(pack.measure_pack_voltage()*1000.0))
    b = bytearray()
    b += soc_pct.to_bytes(2, byteorder='big', signed=False)
    b += pack_v_mV.to_bytes(4, byteorder='big', signed=False)
    return bytes(b)

def pack_fault(code, text):
    b = bytearray()
    b += bytes([code])
    txt = text.encode()[:7]
    b += txt
    return bytes(b)

# Main simulation
def run_simulation():
    sim_can = SimCAN()
    pack = Pack()

    t = 0.0
    steps = int(SIM_TIME / SIM_DT)

    # logs
    sim_rows = []

    # create a simple driving profile: discharge at 2A for first 200s, then charge 1A, then inject fault
    for step in range(steps):
        # user profile
        if t < 200:
            i_pack = 2.0  # discharge 2A
        elif t < 400:
            i_pack = -1.0  # charging at 1A
        else:
            i_pack = 0.5  # small discharge

        # inject an overvoltage fault at t ~ 320s on cell 0 by forcing cell voltage
        if abs(t-320.0) < 1e-6:
            print('*** Injecting artificial overvoltage on cell 0')
            pack.cells[0].voltage = OVERVOLTAGE_V + 0.05

        # apply current to pack (pack-level current)
        pack.apply_charge_discharge_current(i_pack, SIM_DT)

        # balancing
        pack.step_balancing(SIM_DT)

        # cooling
        pack.step_cooling()

        # detect faults
        faults = pack.detect_faults()
        if faults:
            # send fault frames for each
            for idx, f in enumerate(faults):
                typ, cell_idx, val = f
                code = 1 if typ=='OVERVOLTAGE' else 2
                sim_can.send(CAN_ID_FAULT, pack_fault(code, f"{typ}{cell_idx}"))
            # initiate shutdown action
            pack.shutdown = True
            print(f"Shutdown triggered at t={t}s due to faults: {faults}")

        # send periodic telemetry every second
        if step % 1 == 0:
            sim_can.send(CAN_ID_CELL_VOLTAGE, pack_cell_voltages(pack.cells))
            sim_can.send(CAN_ID_CELL_TEMP, pack_cell_temps(pack.cells))
            sim_can.send(CAN_ID_SOC_STATUS, pack_soc_status(pack))

        # log
        sim_rows.append({
            't': t,
            'pack_v': pack.measure_pack_voltage(),
            'soc': pack.pack_soc(),
            'shutdown': pack.shutdown,
            'cooling_on': pack.cooling_on,
            'cell_v0': pack.cells[0].voltage,
            'cell_v1': pack.cells[1].voltage,
            'cell_v2': pack.cells[2].voltage,
            'cell_v3': pack.cells[3].voltage,
            'cell_t0': pack.cells[0].temp,
            'cell_t1': pack.cells[1].temp,
            'cell_t2': pack.cells[2].temp,
            'cell_t3': pack.cells[3].temp,
        })

        # if shutdown, stop driving current (simulate contactor open)
        if pack.shutdown:
            i_pack = 0.0

        t += SIM_DT
        pack.time = t

    # save logs
    df = pd.DataFrame(sim_rows)
    df.to_csv('sim_log.csv', index=False)
    print('Simulation log saved to sim_log.csv')

    # plots
    plt.figure()
    plt.plot(df['t'], df['soc']*100)
    plt.xlabel('Time (s)')
    plt.ylabel('Pack SOC (%)')
    plt.title('Pack SOC vs Time')
    plt.grid(True)
    plt.savefig('soc_plot.png')
    print('Saved soc_plot.png')

    plt.figure()
    plt.plot(df['t'], df['cell_v0'], label='cell0')
    plt.plot(df['t'], df['cell_v1'], label='cell1')
    plt.plot(df['t'], df['cell_v2'], label='cell2')
    plt.plot(df['t'], df['cell_v3'], label='cell3')
    plt.xlabel('Time (s)')
    plt.ylabel('Cell Voltage (V)')
    plt.title('Cell Voltages')
    plt.legend()
    plt.grid(True)
    plt.savefig('voltages_plot.png')
    print('Saved voltages_plot.png')

    plt.figure()
    plt.plot(df['t'], df['cell_t0'], label='cell0')
    plt.plot(df['t'], df['cell_t1'], label='cell1')
    plt.plot(df['t'], df['cell_t2'], label='cell2')
    plt.plot(df['t'], df['cell_t3'], label='cell3')
    plt.xlabel('Time (s)')
    plt.ylabel('Cell Temp (C)')
    plt.title('Cell Temperatures')
    plt.legend()
    plt.grid(True)
    plt.savefig('temps_plot.png')
    print('Saved temps_plot.png')

    print('CAN log is in can_log.csv, sim log in sim_log.csv, plots saved as PNG files.')

if __name__ == '__main__':
    run_simulation()
