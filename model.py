import os
import gurobipy as grb

from slice import Slice
from oran import Oran


def model(
    slices: list[Slice],
    oran_arch: Oran,
    H: int,
    t: int,
    state: dict,
    config: dict,
    reall: int = 1,
    n_binary: int = 2
) -> tuple[grb.Model, dict]:
    m = grb.Model("mpc-proxy")
    
    m.Params.MIPGap = config.get("MIPGap", 0.01)
    m.Params.OutputFlag = config.get("OutputFlag", 1)
    
    nECs = len(oran_arch.get_ecs())
    
    w_rev = float(config.get("w_rev", 1.0))
    w_power = float(config.get("w_power", 1.0 / nECs))
    w_reall = float(config.get("w_reall", 0.02))

    P_max = float(config.get("P_max", 1.0))
    gamma = float(config.get("gamma", 0.7))
    P_fix_net = float(config.get("P_fix_net", 1.0))
    ksi_erc = float(config.get("ksi_erc", 1.0))
    ksi_ee = float(config.get("ksi_ee", 1.0))

    # variable type 
    
    def vtype_X(_: int) -> int:
        return grb.GRB.BINARY  # X binary for all h

    def vtype_other(h: int) -> int:
        # others: binary only in first n_binary steps
        if 0 <= h < n_binary:
            return grb.GRB.BINARY
        return grb.GRB.CONTINUOUS
    
    #Helper για να αποφασίσω “AND linearization” vs McCormick
    def in_binary_window(h: int) -> bool:
        return 0 <= h < n_binary

   
    def slice_h_set(s: Slice) -> list[int]:
        return (([-1] if s.get_one(t - 1) else []) + s.get_active_times(t))

    def slice_h_active_only(s: Slice) -> list[int]:
        return s.get_active_times(t)

    def slice_h_reconfig(s: Slice) -> list[int]:
        return s.get_reconfig_times(t)

    
    # Variable key sets
    X_keys = [(s.get_id(), h) for s in slices for h in slice_h_set(s)]

    x_keys = [
        (s.get_id(), f, e, h)
        for s in slices
        for f in s.get_F()
        for e in range(nECs)
        for h in slice_h_set(s)
    ]

    y_keys = [
        (s.get_id(), f, h)
        for s in slices
        for f in s.get_F()
        for h in slice_h_set(s)
    ]

    # EC->RC between f and f+1 at EC e (f up to last-1)
    xy_keys = [
        (s.get_id(), f, e, h)
        for s in slices
        for f in sorted(s.get_F())[:-1]
        for e in range(nECs)
        for h in slice_h_set(s)
    ]

    C_keys = [(e, h) for e in range(nECs) for h in range(-1, H - t)]
    B_keys = [(e, h) for e in range(nECs) for h in range(-1, H - t)]

    u_keys = [(e, h) for e in range(nECs) for h in range(H - t)]
    v_keys = [(e, h) for e in range(nECs) for h in range(H - t)]

    dxx_keys = [
        (sid, f, e, h)
        for s in slices
        for sid in [s.get_id()]
        for h in slice_h_reconfig(s)
        for f in s.get_F()
        for e in range(nECs)
    ]

    dxy_keys = [
        (sid, f, e, h)
        for s in slices
        for sid in [s.get_id()]
        for h in slice_h_reconfig(s)
        for f in s.get_F()
        for e in range(nECs)
    ]

    dyx_keys = [
        (sid, f, h)
        for s in slices
        for sid in [s.get_id()]
        for h in slice_h_reconfig(s)
        for f in s.get_F()
    ]


    X = m.addVars(
        X_keys,
        vtype=[vtype_X(h) for (_, h) in X_keys],
        lb=0,
        ub=1,
        name="X",
    )
    x = m.addVars(
        x_keys,
        vtype=[vtype_other(h) for (_, _, _, h) in x_keys],
        lb=0,
        ub=1,
        name="x",
    )
    y = m.addVars(
        y_keys,
        vtype=[vtype_other(h) for (_, _, h) in y_keys],
        lb=0,
        ub=1,
        name="y",
    )
    xy = m.addVars(
        xy_keys,
        vtype=[vtype_other(h) for (_, _, _, h) in xy_keys],
        lb=0,
        ub=1,
        name="xy",
    )

    C = m.addVars(C_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="C")  # used CPU per EC
    B = m.addVars(B_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="B")  # used FH BW per EC

    u = m.addVars(
        u_keys,
        vtype=[vtype_other(h) for (_, h) in u_keys],
        lb=0,
        ub=1,
        name="u",
    )
    v = m.addVars(
        v_keys,
        vtype=[vtype_other(h) for (_, h) in v_keys],
        lb=0,
        ub=1,
        name="v",
    )

    dxx = m.addVars(dxx_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="dxx")
    dxy = m.addVars(dxy_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="dxy")
    dyx = m.addVars(dyx_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="dyx")
                        
    # Initial conditions (h=-1) only if slice was active at (t-1)
    
    X_init = state["X"]
    x_init = state["x"]
    y_init = state["y"]

    m.addConstrs(
        (X[s.get_id(), -1] == float(X_init[s.get_id()]))
        for s in slices
        if s.get_one(t - 1)
    )
    m.addConstrs(
        (x[s.get_id(), f, e, -1] == float(x_init[(s.get_id(), f, e)]))
        for s in slices
        if s.get_one(t - 1)
        for f in s.get_F()
        for e in range(nECs)
    )
    m.addConstrs(
        (y[s.get_id(), f, -1] == float(y_init[(s.get_id(), f)]))
        for s in slices
        if s.get_one(t - 1)
        for f in s.get_F()
    )

    C_init = state["C"]
    B_init = state["B"]
    m.addConstrs((C[e, -1] == float(C_init[e])) for e in range(nECs))
    m.addConstrs((B[e, -1] == float(B_init[e])) for e in range(nECs))


    #Constraints per time slot t + h across H:
    # Computing capacity dynamics
    m.addConstrs(
        (
            C[e, h]
            == C[e, h - 1]
            + grb.quicksum(
                (
                    (x[s.get_id(), f, e, h] if s.get_one(t + h) else 0.0)
                    - (x[s.get_id(), f, e, h - 1] if s.get_one(t + h - 1) else 0.0)
                ) * float(s.get_C()[f])
                for s in slices
                for f in s.get_F()
            )
        )
        for e in range(nECs)
        for h in range(H-t)
    )
    # Bandwidth capacity dynamics
    m.addConstrs(
        (
            B[e, h]
            == B[e, h - 1]
            + grb.quicksum(
                (
                    (x[s.get_id(), 0, e, h] if s.get_one(t + h) else 0.0)
                    - (x[s.get_id(), 0, e, h - 1] if s.get_one(t + h - 1) else 0.0)
                ) * float(s.get_B()[(-1, 0)])
                for s in slices
            )
        )
        for e in range(nECs)
        for h in range(0, H - t)
    )

    # Computing capacity on Edge and Regional Cloud
    m.addConstrs(
        (
            grb.quicksum(
                x[s.get_id(), f, e, h] * float(s.get_C()[f])
                for s in slices
                if s.get_one(t + h)
                for f in s.get_F()
            )
            <= float(oran_arch.get_ecs()[e])
        )
        for e in range(nECs)
        for h in range(0, H - t)
    )

    m.addConstrs(
        (
            grb.quicksum(
                y[s.get_id(), f, h] * float(s.get_C()[f])
                for s in slices
                if s.get_one(t + h)
                for f in s.get_F()
            )
            <= float(oran_arch.get_rc())
        )
        for h in range(0, H - t)
    )

    # One replica per vnf for an active slice 
    m.addConstrs(
        (
            grb.quicksum(x[s.get_id(), f, e, h] for e in range(nECs))
            + y[s.get_id(), f, h]
            == X[s.get_id(), h]
        )
        for s in slices
        for f in s.get_F()
        for h in slice_h_active_only(s)
    )
    
    # f=0 cannot be on RC
    m.addConstrs(
        (y[s.get_id(), 0, h] == 0.0)
        for s in slices
        for h in slice_h_active_only(s)
    )

    # Adapt a service function chain execution model
    m.addConstrs(
        (x[s.get_id(), f, e, h] <= x[s.get_id(), f - 1, e, h])
        for s in slices
        for f in (s.get_F() - {0})
        for e in range(nECs)
        for h in slice_h_active_only(s)
    )

    m.addConstrs(
        (y[s.get_id(), f, h] <= y[s.get_id(), f + 1, h])
        for s in slices
        for f in sorted(s.get_F())[:-1]
        for h in slice_h_active_only(s)
    )
    m.addConstrs(
        (grb.quicksum(x[s.get_id(), f, e, h] + x[s.get_id(), f + 1, e, h] for e in range(nECs)) <= y[s.get_id(), f + 1, h])
        for s in slices
        for f in sorted(s.get_F())[:-1]
        for h in slice_h_active_only(s)
    )

    m.addConstrs(xy[s.get_id(), f, e, h] <= x[s.get_id(), f, e, h] 
        for s in slices 
        for f in sorted(s.get_F())[:-1] 
        for e in range(nECs) 
        for h in slice_h_active_only(s))
    m.addConstrs(xy[s.get_id(), f, e, h] <= y[s.get_id(), f + 1, h]
        for s in slices 
        for f in sorted(s.get_F())[:-1] 
        for e in range(nECs) 
        for h in slice_h_active_only(s))
    m.addConstrs(xy[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h] + y[s.get_id(), f + 1, h] - 1
        for s in slices 
        for f in sorted(s.get_F())[:-1] 
        for e in range(nECs) 
        for h in slice_h_active_only(s))   
    
    # Bandwidth constraints 
    m.addConstrs(
        (
            grb.quicksum(
                x[s.get_id(), 0, e, h] * float(s.get_B()[(-1, 0)])
                for s in slices
                if s.get_one(t + h)
            )
            <= float(oran_arch.get_fhs()[e]["bw"])
        )
        for e in range(nECs)
        for h in range(0, H - t)
    )

    m.addConstrs(
        (
            grb.quicksum(
                xy[s.get_id(), f, e, h] * float(s.get_B()[(f, f + 1)])
                for s in slices
                if s.get_one(t + h)
                for f in sorted(s.get_F())[:-1]
            )
            <= float(oran_arch.get_mhs()[e]["bw"])
        )
        for e in range(nECs)
        for h in range(0, H - t)
    )

    # End-to-end delay constraint 
    m.addConstrs(
        (
            grb.quicksum(
                x[s.get_id(), 0, e, h] * float(oran_arch.get_fhs()[e]["del"])
                for e in range(nECs)
            )
            + grb.quicksum(
                xy[s.get_id(), f, e, h] * float(oran_arch.get_mhs()[e]["del"])
                for e in range(nECs)
                for f in sorted(s.get_F())[:-1]
            )
            <= float(s.get_d_max())
        )
        for s in slices
        for h in slice_h_active_only(s)
    )

    # Utilization u and v
    m.addConstrs(
        (u[e, h] >= x[s.get_id(), 0, e, h])
        for e in range(nECs)
        for h in range(0, H - t)
        for s in slices
        if s.get_one(t + h)
    )

    m.addConstrs(
        (v[e, h] >= xy[s.get_id(), f, e, h])
        for e in range(nECs)
        for h in range(0, H - t)
        for s in slices
        if s.get_one(t + h)
        for f in sorted(s.get_F())[:-1]
    )

    # Admitted slice maintenance 
    m.addConstrs(
        (X[s.get_id(), h] >= X[s.get_id(), h - 1])
        for s in slices
        for h in slice_h_reconfig(s)
        if h >= 0 and (s.get_id(), h) in X and (s.get_id(), h - 1) in X
    )

    if reall == 1:
        m.addConstrs(dxx[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h - 1] - x[s.get_id(), f, e, h] - y[s.get_id(), f, h]
            for s in slices 
            for f in s.get_F() 
            for e in range(nECs) 
            for h in slice_h_reconfig(s) 
        )
        m.addConstrs(dxy[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h - 1] - grb.quicksum(x[s.get_id(), f, ee, h] for ee in range(nECs))  
            for s in slices 
            for f in s.get_F() 
            for e in range(nECs) 
            for h in slice_h_reconfig(s) 
        )

        m.addConstrs(dyx[s.get_id(), f, h] >= y[s.get_id(), f, h - 1] - y[s.get_id(), f, h]
            for s in slices 
            for f in s.get_F() 
            for h in slice_h_reconfig(s) 
        )

    # Power consumption 
    pc_ec = grb.quicksum(
        (P_max * gamma * u[e, h]) + ((1.0 - gamma) * (C[e, h] / float(oran_arch.get_ecs()[e])) * P_max)
        for e in range(nECs)
        for h in range(0, H - t)
    )

    pc_fh = grb.quicksum(
        (P_fix_net * u[e, h]) + (B[e, h] / float(oran_arch.get_fhs()[e]["bw"]))
        for e in range(nECs)
        for h in range(0, H - t)
    )

    pc_mh = grb.quicksum(
        (P_fix_net * v[e, h])
        for e in range(nECs)
        for h in range(0, H - t)
    )

    # Revenue
    revenue = grb.quicksum(
        X[s.get_id(), h] * float(s.get_pr())
        for s in slices
        for h in slice_h_active_only(s)
    )

    # Reallocation cost (ABS-DIFF)
    reall_cost = 0.0
    if reall == 1:
        reall_cost = 0.5 * (
            float(ksi_erc) * (grb.quicksum(dxy[s.get_id(), f, e, h] 
                for s in slices for f in s.get_F() for e in range(nECs) for h in slice_h_reconfig(s)) 
                + grb.quicksum(dyx[s.get_id(), f, h] for s in slices for f in s.get_F() for h in slice_h_reconfig(s)))
            + float(ksi_ee) * grb.quicksum(dxx[s.get_id(), f, e, h] for s in slices for f in s.get_F() for e in range(nECs) for h in slice_h_reconfig(s))
        )

    # Objective
    m.setObjective(w_rev * revenue - (w_power * (pc_ec + pc_fh + pc_mh)) - (w_reall * reall_cost), grb.GRB.MAXIMIZE)

    m.optimize()

    # Infeasible handling
    if m.Status == grb.GRB.INFEASIBLE:
        try:
            m.computeIIS()
            m.write("iismodel.ilp")
        except Exception:
            pass
        return m, {}

    if t == 0:
        try:
            m.write(os.path.join(os.getcwd(), "m.lp"))
            m.write(os.path.join(os.getcwd(), "m.mps"))
            m.write(os.path.join(os.getcwd(), "m.sol"))
        except Exception:
            pass

    # Extract solution 
    # Προσθέτω loop για το h ώστε να παιρνω h=0 και h=1 για το ReMPC
    X_sol = {
        (s.get_id(), h): float(X[s.get_id(), h].X)
        for s in slices 
        for h in slice_h_active_only(s)
        if (s.get_id(), h) in X
    }
    x_sol = {
        (s.get_id(), f, e, h): float(x[s.get_id(), f, e, h].X)
        for s in slices for f in s.get_F() for e in range(nECs)
        for h in slice_h_active_only(s)
        if (s.get_id(), f, e, h) in x
    }
    y_sol = {
        (s.get_id(), f, h): float(y[s.get_id(), f, h].X)
        for s in slices for f in s.get_F()
        for h in slice_h_active_only(s)
        if (s.get_id(), f, h) in y
    }
    xy_sol = {
        (s.get_id(), f, e, h): float(xy[s.get_id(), f, e, h].X)
        for s in slices for f in sorted(s.get_F())[:-1] for e in range(nECs)
        for h in slice_h_active_only(s)
        if (s.get_id(), f, e, h) in xy
    }

    sol = {
        "X": X_sol,
        "x": x_sol,
        "y": y_sol,
        "xy": xy_sol,
        "info": {
            "status": int(m.Status),
            "runtime": float(m.Runtime),
            "obj": float(m.ObjVal) if m.SolCount > 0 else None,
            "n_binary": int(n_binary),
            "reall": int(reall),
            # "dx_keys": int(len(dx_keys)),
            # "dy_keys": int(len(dy_keys)),
        },
    }

    return m, sol


def group_model(
    slices: list[Slice],
    oran_arch: Oran,
    H: int,
    t: int,
    time_groups: list[list[int]],
    state: dict,
    config: dict,
    reall: int = 1, 
    W: set = None,         
    shifted_now: dict = None 
) -> tuple[grb.Model, dict]:
    
    m = grb.Model("mpc-proxy")
    
    m.Params.MIPGap = config.get("MIPGap", 0.01)
    m.Params.OutputFlag = config.get("OutputFlag", 1)
    
    nECs = len(oran_arch.get_ecs())
    
    w_rev = float(config.get("w_rev", 1.0))
    w_power = float(config.get("w_power", 1.0 / nECs))
    w_reall = float(config.get("w_reall", 0.02))

    P_max = float(config.get("P_max", 1.0))
    gamma = float(config.get("gamma", 0.7))
    P_fix_net = float(config.get("P_fix_net", 1.0))
    ksi_erc = float(config.get("ksi_erc", 1.0))
    ksi_ee = float(config.get("ksi_ee", 1.0))
   
    def slice_h_set(s: Slice) -> list[int]:
        return (([-1] if s.get_one(t - 1) else []) + times_to_groups(s.get_active_times(t), time_groups))

    def slice_h_active_only(s: Slice) -> list[int]:
        return times_to_groups(s.get_active_times(t), time_groups)

    def slice_h_reconfig(s: Slice) -> list[int]:
        if s.get_one(t - 1):
            return slice_h_active_only(s)
        else:
            return slice_h_active_only(s)[1:]  # If not active at t-1, no need to consider h=0 for reconfig
    def times_to_groups(times: list[int], time_groups: list[list[int]]) -> list[int]:
        groups = set()
        group_idx = 0
        for time in times:
            while True:
                if time > time_groups[group_idx][-1]:  # If time is greater than the last element of the current group
                    group_idx += 1  # Move to the next group
                else:                   
                    if time == time_groups[group_idx][-1]:  # If time is exactly the last element of the current group
                        groups.add(group_idx)  # Add the group index to the bins
                    break

        return list(groups)
    time_groups_len = len(time_groups)
    # Variable key sets
    X_keys = [(s.get_id(), h) for s in slices for h in slice_h_set(s)]

    x_keys = [
        (s.get_id(), f, e, h)
        for s in slices
        for f in s.get_F()
        for e in range(nECs)
        for h in slice_h_set(s)
    ]

    y_keys = [
        (s.get_id(), f, h)
        for s in slices
        for f in s.get_F()
        for h in slice_h_set(s)
    ]

    # EC->RC between f and f+1 at EC e (f up to last-1)
    xy_keys = [
        (s.get_id(), f, e, h)
        for s in slices
        for f in sorted(s.get_F())[:-1]
        for e in range(nECs)
        for h in slice_h_set(s)
    ]

    C_keys = [(e, h) for e in range(nECs) for h in range(-1, time_groups_len)]
    B_keys = [(e, h) for e in range(nECs) for h in range(-1, time_groups_len)]

    u_keys = [(e, h) for e in range(nECs) for h in range(time_groups_len)]
    v_keys = [(e, h) for e in range(nECs) for h in range(time_groups_len)]
    dxx_keys = [
        (sid, f, e, h)
        for s in slices
        for sid in [s.get_id()]
        for h in slice_h_reconfig(s)
        for f in s.get_F()
        for e in range(nECs)
    ]

    dxy_keys = [
        (sid, f, e, h)
        for s in slices
        for sid in [s.get_id()]
        for h in slice_h_reconfig(s)
        for f in s.get_F()
        for e in range(nECs)
    ]

    dyx_keys = [
        (sid, f, h)
        for s in slices
        for sid in [s.get_id()]
        for h in slice_h_reconfig(s)
        for f in s.get_F()
    ]


    X = m.addVars(
        X_keys,
        vtype=grb.GRB.BINARY,
        lb=0,
        ub=1,
        name="X",
    )
    x = m.addVars(
        x_keys,
        vtype=grb.GRB.BINARY,
        lb=0,
        ub=1,
        name="x",
    )
    y = m.addVars(
        y_keys,
        vtype=grb.GRB.BINARY,
        lb=0,
        ub=1,
        name="y",
    )
    xy = m.addVars(
        xy_keys,
        vtype=grb.GRB.BINARY,
        lb=0,
        ub=1,
        name="xy",
    )

    C = m.addVars(C_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="C")  # used CPU per EC
    B = m.addVars(B_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="B")  # used FH BW per EC

    u = m.addVars(
        u_keys,
        vtype=grb.GRB.CONTINUOUS,
        lb=0,
        ub=1,
        name="u",
    )
    v = m.addVars(
        v_keys,
        vtype=grb.GRB.CONTINUOUS,
        lb=0,
        ub=1,
        name="v",
    )

    dxx = m.addVars(dxx_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="dxx")
    dxy = m.addVars(dxy_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="dxy")
    dyx = m.addVars(dyx_keys, vtype=grb.GRB.CONTINUOUS, lb=0.0, name="dyx")

    # ReMPC: Fix slices NOT in W μόνο στο τωρινό βήμα h=0 
    if W is not None and shifted_now is not None:
        for s in slices:
            sid = int(s.get_id())
            if sid in W: # Αν είναι στο W, ο solver αποφασίζει ελεύθερα
                continue
            if sid not in shifted_now:
                continue
            F = [int(ff) for ff in s.get_F()]
            for h, time_group in enumerate(time_groups):
                # Fix X (Acceptance) βάσει της προηγούμενης πρόβλεψης
                if (sid, h) in X:
                    if (t + time_group[-1]) in shifted_now[sid]["X"]:
                        val_X = shifted_now[sid]["X"][t + time_group[-1]]
                        X[sid, h].lb = val_X
                        X[sid, h].ub = val_X

                # Fix y (Placement στο RC)
                for f in F:
                    if (sid, f, h) in y:
                        if (t + time_group[-1]) in shifted_now[sid]["X"]:
                            val_y = shifted_now[sid]["y"][f][t + time_group[-1]]
                            y[sid, f, h].lb = val_y
                            y[sid, f, h].ub = val_y
                    
                    # Fix x (Placement στα ECs) 
                    for e in range(nECs):
                        if (sid, f, e, h) in x:
                            if (t + time_group[-1]) in shifted_now[sid]["X"]:
                                val_x = shifted_now[sid]["x"][(f, e)][t + time_group[-1]]
                                x[sid, f, e, h].lb = val_x
                                x[sid, f, e, h].ub = val_x
                        
    # Initial conditions (h=-1) only if slice was active at (t-1)
    
    X_init = state["X"]
    x_init = state["x"]
    y_init = state["y"]

    m.addConstrs(
        (X[s.get_id(), -1] == float(X_init[s.get_id()]))
        for s in slices
        if s.get_one(t - 1)
    )
    m.addConstrs(
        (x[s.get_id(), f, e, -1] == float(x_init[(s.get_id(), f, e)]))
        for s in slices
        if s.get_one(t - 1)
        for f in s.get_F()
        for e in range(nECs)
    )
    m.addConstrs(
        (y[s.get_id(), f, -1] == float(y_init[(s.get_id(), f)]))
        for s in slices
        if s.get_one(t - 1)
        for f in s.get_F()
    )

    C_init = state["C"]
    B_init = state["B"]
    m.addConstrs((C[e, -1] == float(C_init[e])) for e in range(nECs))
    m.addConstrs((B[e, -1] == float(B_init[e])) for e in range(nECs))


    #Constraints per time slot t + h across H:
    # Computing capacity dynamics
    m.addConstrs(
        (
            C[e, h]
            == C[e, h - 1]
            + grb.quicksum(
                (
                    (x[s.get_id(), f, e, h] if s.get_one(t + time_groups[h][-1]) else 0.0)
                    - (x[s.get_id(), f, e, h - 1] if s.get_one(t + (- 1 if h == 0 else time_groups[h - 1][-1])) else 0.0)
                ) * float(s.get_C()[f])
                for s in slices
                for f in s.get_F()
            )
        )
        for e in range(nECs)
        for h in range(time_groups_len)
    )
    # Bandwidth capacity dynamics
    m.addConstrs(
        (
            B[e, h]
            == B[e, h - 1]
            + grb.quicksum(
                (
                    (x[s.get_id(), 0, e, h] if s.get_one(t + time_groups[h][-1]) else 0.0)
                    - (x[s.get_id(), 0, e, h - 1] if s.get_one(t + (-1 if h == 0 else time_groups[h - 1][-1])) else 0.0)
                ) * float(s.get_B()[(-1, 0)])
                for s in slices
            )
        )
        for e in range(nECs)
        for h in range(time_groups_len)
    )

    # Computing capacity on Edge and Regional Cloud
    m.addConstrs(
        (
            grb.quicksum(
                x[s.get_id(), f, e, h] * float(s.get_C()[f])
                for s in slices
                if s.get_one(t + time_groups[h][-1])
                for f in s.get_F()
            )
            <= float(oran_arch.get_ecs()[e])
        )
        for e in range(nECs)
        for h in range(time_groups_len)
    )

    m.addConstrs(
        (
            grb.quicksum(
                y[s.get_id(), f, h] * float(s.get_C()[f])
                for s in slices
                if s.get_one(t + time_groups[h][-1])
                for f in s.get_F()
            )
            <= float(oran_arch.get_rc())
        )
        for h in range(time_groups_len)
    )

    # One replica per vnf for an active slice 
    m.addConstrs(
        (
            grb.quicksum(x[s.get_id(), f, e, h] for e in range(nECs))
            + y[s.get_id(), f, h]
            == X[s.get_id(), h]
        )
        for s in slices
        for f in s.get_F()
        for h in slice_h_active_only(s)
    )
    
    # f=0 cannot be on RC
    m.addConstrs(
        (y[s.get_id(), 0, h] == 0.0)
        for s in slices
        for h in slice_h_active_only(s)
    )

    # Adapt a service function chain execution model
    m.addConstrs(
        (x[s.get_id(), f, e, h] <= x[s.get_id(), f - 1, e, h])
        for s in slices
        for f in (s.get_F() - {0})
        for e in range(nECs)
        for h in slice_h_active_only(s)
    )

    m.addConstrs(
        (y[s.get_id(), f, h] <= y[s.get_id(), f + 1, h])
        for s in slices
        for f in sorted(s.get_F())[:-1]
        for h in slice_h_active_only(s)
    )

    m.addConstrs(xy[s.get_id(), f, e, h] <= x[s.get_id(), f, e, h] 
        for s in slices 
        for f in sorted(s.get_F())[:-1] 
        for e in range(nECs) 
        for h in slice_h_active_only(s))
    m.addConstrs(xy[s.get_id(), f, e, h] <= y[s.get_id(), f + 1, h]
        for s in slices 
        for f in sorted(s.get_F())[:-1] 
        for e in range(nECs) 
        for h in slice_h_active_only(s))
    m.addConstrs(xy[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h] + y[s.get_id(), f + 1, h] - 1
        for s in slices 
        for f in sorted(s.get_F())[:-1] 
        for e in range(nECs) 
        for h in slice_h_active_only(s))   
    
    # Bandwidth constraints 
    m.addConstrs(
        (
            grb.quicksum(
                x[s.get_id(), 0, e, h] * float(s.get_B()[(-1, 0)])
                for s in slices
                if s.get_one(t + time_groups[h][-1])
            )
            <= float(oran_arch.get_fhs()[e]["bw"])
        )
        for e in range(nECs)
        for h in range(time_groups_len)
    )

    m.addConstrs(
        (
            grb.quicksum(
                xy[s.get_id(), f, e, h] * float(s.get_B()[(f, f + 1)])
                for s in slices
                if s.get_one(t + time_groups[h][-1])
                for f in sorted(s.get_F())[:-1]
            )
            <= float(oran_arch.get_mhs()[e]["bw"])
        )
        for e in range(nECs)
        for h in range(0, time_groups_len)
    )

    # End-to-end delay constraint 
    m.addConstrs(
        (
            grb.quicksum(
                x[s.get_id(), 0, e, h] * float(oran_arch.get_fhs()[e]["del"])
                for e in range(nECs)
            )
            + grb.quicksum(
                xy[s.get_id(), f, e, h] * float(oran_arch.get_mhs()[e]["del"])
                for e in range(nECs)
                for f in sorted(s.get_F())[:-1]
            )
            <= float(s.get_d_max())
        )
        for s in slices
        for h in slice_h_active_only(s)
    )

    # Utilization u and v
    m.addConstrs(
        (u[e, h] >= x[s.get_id(), 0, e, h])
        for e in range(nECs)
        for h in range(time_groups_len)
        for s in slices
        if s.get_one(t + time_groups[h][-1])
    )

    m.addConstrs(
        (v[e, h] >= xy[s.get_id(), f, e, h])
        for e in range(nECs)
        for h in range(time_groups_len)
        for s in slices
        if s.get_one(t + time_groups[h][-1])
        for f in sorted(s.get_F())[:-1]
    )

    # Admitted slice maintenance
    m.addConstrs(
        (X[s.get_id(), h] >= X[s.get_id(), h - 1])
        for s in slices
        for h in slice_h_reconfig(s)
    )


    if reall == 1:
        m.addConstrs(dxx[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h - 1] - x[s.get_id(), f, e, h] - y[s.get_id(), f, h]
            for s in slices 
            for f in s.get_F() 
            for e in range(nECs) 
            for h in slice_h_reconfig(s) 
        )
        m.addConstrs(dxy[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h - 1] - grb.quicksum(x[s.get_id(), f, ee, h] for ee in range(nECs))  
            for s in slices 
            for f in s.get_F() 
            for e in range(nECs) 
            for h in slice_h_reconfig(s) 
        )

        m.addConstrs(dyx[s.get_id(), f, h] >= y[s.get_id(), f, h - 1] - y[s.get_id(), f, h]
            for s in slices 
            for f in s.get_F() 
            for h in slice_h_reconfig(s) 
        )

    # Power consumption 
    pc_ec = grb.quicksum(
        (P_max * gamma * u[e, h]) + ((1.0 - gamma) * (C[e, h] / float(oran_arch.get_ecs()[e])) * P_max)
        for e in range(nECs)
        for h in range(time_groups_len)
    )

    pc_fh = grb.quicksum(
        (P_fix_net * u[e, h]) + (B[e, h] / float(oran_arch.get_fhs()[e]["bw"]))
        for e in range(nECs)
        for h in range(time_groups_len)
    )

    pc_mh = grb.quicksum(
        (P_fix_net * v[e, h])
        for e in range(nECs)
        for h in range(time_groups_len)
    )

    # Revenue
    revenue = grb.quicksum(
        X[s.get_id(), h] * float(s.get_pr())
        for s in slices
        for h in slice_h_active_only(s)
    )

    # Reallocation cost (ABS-DIFF)
    reall_cost = 0.0
    if reall == 1:
        reall_cost = 0.5 * (
            float(ksi_erc) * (grb.quicksum(dxy[s.get_id(), f, e, h] 
                for s in slices for f in s.get_F() for e in range(nECs) for h in slice_h_reconfig(s)) 
                + grb.quicksum(dyx[s.get_id(), f, h] for s in slices for f in s.get_F() for h in slice_h_reconfig(s)))
            + float(ksi_ee) * grb.quicksum(dxx[s.get_id(), f, e, h] for s in slices for f in s.get_F() for e in range(nECs) for h in slice_h_reconfig(s))
        )

    # Objective
    m.setObjective(w_rev * revenue - (w_power * (pc_ec + pc_fh + pc_mh)) - (w_reall * reall_cost), grb.GRB.MAXIMIZE)

    m.optimize()

    # Infeasible handling
    if m.Status == grb.GRB.INFEASIBLE:
        try:
            # with open("test.txt", "w") as f:
            m.computeIIS()
            m.write("iismodel.ilp")
        except Exception:
            pass
        return m, {}

    if t == 0:
        try:
            m.write(os.path.join(os.getcwd(), "m.lp"))
            m.write(os.path.join(os.getcwd(), "m.mps"))
            m.write(os.path.join(os.getcwd(), "m.sol"))
        except Exception:
            pass

    # Extract solution 
    # Προσθέτω loop για το h ώστε να παιρνω h=0 και h=1 για το ReMPC
    X_sol = {
        (s.get_id(), h): float(X[s.get_id(), h].X)
        for s in slices 
        for h in slice_h_active_only(s)
        if (s.get_id(), h) in X
    }
    x_sol = {
        (s.get_id(), f, e, h): float(x[s.get_id(), f, e, h].X)
        for s in slices for f in s.get_F() for e in range(nECs)
        for h in slice_h_active_only(s)
        if (s.get_id(), f, e, h) in x
    }
    y_sol = {
        (s.get_id(), f, h): float(y[s.get_id(), f, h].X)
        for s in slices for f in s.get_F()
        for h in slice_h_active_only(s)
        if (s.get_id(), f, h) in y
    }
    xy_sol = {
        (s.get_id(), f, e, h): float(xy[s.get_id(), f, e, h].X)
        for s in slices for f in sorted(s.get_F())[:-1] for e in range(nECs)
        for h in slice_h_active_only(s)
        if (s.get_id(), f, e, h) in xy
    }

    sol = {
        "X": X_sol,
        "x": x_sol,
        "y": y_sol,
        "xy": xy_sol,
        "info": {
            "status": int(m.Status),
            "runtime": float(m.Runtime),
            "obj": float(m.ObjVal) if m.SolCount > 0 else None,
            "reall": int(reall),
            # "dx_keys": int(len(dx_keys)),
            # "dy_keys": int(len(dy_keys)),
        },
    }
    # for s in slices:
    #     sid = s.get_id()
    #     if sid == 3 and t == 1:
    #             with open("test.txt", "w") as f:
    #                 values = [sol["X"][(sid, i)] for i in range(len(time_groups)) if (sid, i) in sol["X"]]
    #                 f.write(f"{values}, t={t}, {slice_h_active_only(s)}")

    return m, sol
