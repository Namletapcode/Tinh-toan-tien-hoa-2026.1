import random
import numpy as np


class FJSPNeighborhoodOperators:
    def __init__(self, problem):
        self.problem = problem
        self.total_ops = self._infer_total_operations()
        self._flat_ops = self._build_flat_operations()
        self._job_offsets = self._build_job_offsets()
        self.num_operators = 7

    def _infer_total_operations(self):
        if hasattr(self.problem, "total_operations"):
            return int(self.problem.total_operations)

        instance = getattr(self.problem, "instance", None)
        if instance is not None:
            if hasattr(instance, "operation_count"):
                return int(instance.operation_count)
            if hasattr(instance, "total_operations"):
                return int(instance.total_operations)
            if hasattr(instance, "jobs"):
                return sum(len(job) for job in instance.jobs)

        raise AttributeError("Unable to infer total_operations from FJSPProblem")

    def _build_flat_operations(self):
        instance = getattr(self.problem, "instance", None)
        if instance is not None and hasattr(instance, "jobs"):
            return tuple(options for job in instance.jobs for options in job)
        return ()

    def _build_job_offsets(self):
        instance = getattr(self.problem, "instance", None)
        if instance is not None:
            if hasattr(instance, "operation_offsets"):
                return tuple(int(v) for v in instance.operation_offsets)
            if hasattr(instance, "jobs"):
                offsets = []
                acc = 0
                for job in instance.jobs:
                    offsets.append(acc)
                    acc += len(job)
                return tuple(offsets)
        return ()

    def _split_vector(self, decision_vector):
        vec = np.array(decision_vector, copy=True)
        os_part = vec[:self.total_ops].copy()
        ms_part = vec[self.total_ops:].copy()
        return os_part, ms_part

    def _merge_vector(self, os_part, ms_part):
        return np.concatenate([os_part, ms_part])

    @staticmethod
    def _op_fields(op, fallback_job=0, fallback_op_idx=0):
        job = getattr(op, "job", getattr(op, "job_id", fallback_job))
        op_num = getattr(op, "operation", getattr(op, "op_index", fallback_op_idx))
        machine = getattr(op, "machine", getattr(op, "machine_id", None))
        start = float(getattr(op, "start", getattr(op, "start_time", 0)))
        end = float(getattr(op, "end", getattr(op, "end_time", start)))
        return int(job), int(op_num), machine, start, end

    def _build_tight_predecessors(self, solution, os_part):
        schedule = getattr(solution, "schedule", None)
        if schedule is None or not hasattr(schedule, "operations"):
            return None

        ops = schedule.operations
        n = len(ops)
        if n == 0 or n != len(os_part):
            return None

        parsed = []
        job_counts = {}
        for idx, op in enumerate(ops):
            fallback_job = int(os_part[idx])
            seq_num = job_counts.get(fallback_job, 0)
            job_counts[fallback_job] = seq_num + 1
            parsed.append(self._op_fields(op, fallback_job=fallback_job, fallback_op_idx=seq_num))

        makespan = max(item[4] for item in parsed)
        terminals = [idx for idx, item in enumerate(parsed) if abs(item[4] - makespan) <= 1e-6]
        if not terminals:
            return None

        by_job = {}
        for idx, (job, op_num, _, _, _) in enumerate(parsed):
            by_job.setdefault(job, []).append((op_num, idx))
        job_pred = [None] * n
        for entries in by_job.values():
            entries.sort()
            for (_, prev_idx), (_, curr_idx) in zip(entries, entries[1:]):
                job_pred[curr_idx] = prev_idx

        by_machine = {}
        for idx, (_, _, machine, start, end) in enumerate(parsed):
            if machine is not None:
                by_machine.setdefault(machine, []).append((start, end, idx))
        mach_pred = [None] * n
        for entries in by_machine.values():
            entries.sort()
            for (_, _, prev_idx), (_, _, curr_idx) in zip(entries, entries[1:]):
                mach_pred[curr_idx] = prev_idx

        tight_job_pred = [None] * n
        tight_mach_pred = [None] * n
        for idx, (_, _, _, start, _) in enumerate(parsed):
            jp = job_pred[idx]
            if jp is not None and abs(parsed[jp][4] - start) <= 1e-6:
                tight_job_pred[idx] = jp
            mp = mach_pred[idx]
            if mp is not None and abs(parsed[mp][4] - start) <= 1e-6:
                tight_mach_pred[idx] = mp

        return parsed, terminals, tight_job_pred, tight_mach_pred

    def _find_critical_indices(self, solution, os_part):
        graph = self._build_tight_predecessors(solution, os_part)
        if graph is None:
            return list(range(len(os_part)))

        _, terminals, tight_job_pred, tight_mach_pred = graph
        critical = set(terminals)
        stack = list(terminals)
        while stack:
            curr = stack.pop()
            for pred in (tight_job_pred[curr], tight_mach_pred[curr]):
                if pred is not None and pred not in critical:
                    critical.add(pred)
                    stack.append(pred)

        return sorted(critical) if critical else list(range(len(os_part)))

    def _sample_critical_blocks(self, solution, os_part):
        graph = self._build_tight_predecessors(solution, os_part)
        if graph is None:
            return []

        parsed, terminals, tight_job_pred, tight_mach_pred = graph
        curr = random.choice(terminals)
        path = [curr]
        visited = {curr}
        while True:
            candidates = []
            for pred in (tight_job_pred[curr], tight_mach_pred[curr]):
                if pred is not None and pred not in visited:
                    candidates.append(pred)
            if not candidates:
                break
            if len(candidates) == 2 and candidates[0] == candidates[1]:
                candidates = [candidates[0]]
            curr = random.choice(candidates)
            visited.add(curr)
            path.append(curr)

        path.reverse()
        if len(path) < 2:
            return []

        blocks = []
        current_block = [path[0]]
        for nxt in path[1:]:
            prev = current_block[-1]
            same_machine = (
                parsed[prev][2] is not None
                and parsed[prev][2] == parsed[nxt][2]
                and abs(parsed[prev][4] - parsed[nxt][3]) <= 1e-6
            )
            if same_machine:
                current_block.append(nxt)
            else:
                if len(current_block) >= 2:
                    blocks.append(current_block)
                current_block = [nxt]
        if len(current_block) >= 2:
            blocks.append(current_block)

        return blocks

    def _os_to_ms_indices(self, solution, os_part):
        if not self._job_offsets:
            return list(range(len(os_part)))

        schedule = getattr(solution, "schedule", None)
        if (schedule is not None and hasattr(schedule, "operations")
                and len(schedule.operations) == len(os_part)):
            mapping = []
            counts = {}
            for idx, op in enumerate(schedule.operations):
                fallback_job = int(os_part[idx])
                seq_num = counts.get(fallback_job, 0)
                counts[fallback_job] = seq_num + 1
                job, op_num, _, _, _ = self._op_fields(op, fallback_job=fallback_job, fallback_op_idx=seq_num)
                mapping.append(self._job_offsets[job] + op_num)
            return mapping

        counts = {}
        mapping = []
        for gene in os_part:
            job = int(gene)
            op_num = counts.get(job, 0)
            counts[job] = op_num + 1
            mapping.append(self._job_offsets[job] + op_num)
        return mapping

    def _find_critical_mutable_ms_indices(self, solution, os_part, all_mutable):
        os_to_ms = self._os_to_ms_indices(solution, os_part)
        crit_os = self._find_critical_indices(solution, os_part)
        mutable_set = set(all_mutable)
        crit_ms = sorted({os_to_ms[idx] for idx in crit_os if os_to_ms[idx] in mutable_set})
        return crit_ms if crit_ms else all_mutable

    @staticmethod
    def _move_token_before(tokens, moving_id, anchor_id):
        if moving_id == anchor_id:
            return
        moving_pos = next(pos for pos, (oid, _) in enumerate(tokens) if oid == moving_id)
        item = tokens.pop(moving_pos)
        anchor_pos = next(pos for pos, (oid, _) in enumerate(tokens) if oid == anchor_id)
        tokens.insert(anchor_pos, item)

    @staticmethod
    def _move_token_after(tokens, moving_id, anchor_id):
        if moving_id == anchor_id:
            return
        moving_pos = next(pos for pos, (oid, _) in enumerate(tokens) if oid == moving_id)
        item = tokens.pop(moving_pos)
        anchor_pos = next(pos for pos, (oid, _) in enumerate(tokens) if oid == anchor_id)
        tokens.insert(anchor_pos + 1, item)

    def _op_n1_n6_critical_block(self, solution, os_part):
        if len(os_part) < 2:
            return os_part

        blocks = self._sample_critical_blocks(solution, os_part)
        if not blocks:
            return self._op_n5_critical_insert_os(solution, os_part)

        tokens = [(idx, int(gene)) for idx, gene in enumerate(os_part)]
        num_blocks = len(blocks)

        for b_idx, block in enumerate(blocks):
            pos_map = {oid: pos for pos, (oid, _) in enumerate(tokens)}
            ordered = sorted(block, key=lambda oid: pos_map[oid])
            if len(ordered) < 2:
                continue

            head_id = ordered[0]
            tail_id = ordered[-1]
            head_job = os_part[head_id]
            tail_job = os_part[tail_id]

            if num_blocks == 1:
                role = random.choice(("head", "tail"))
            elif b_idx == 0:
                role = "head"
            elif b_idx == num_blocks - 1:
                role = "tail"
            else:
                role = "middle"

            if role == "head":
                pool = [oid for oid in ordered[:-1] if os_part[oid] != tail_job] or ordered[:-1]
                chosen = random.choice(pool)
                self._move_token_after(tokens, chosen, tail_id)
            elif role == "tail":
                pool = [oid for oid in ordered[1:] if os_part[oid] != head_job] or ordered[1:]
                chosen = random.choice(pool)
                self._move_token_before(tokens, chosen, head_id)
            else:
                middle = ordered[1:-1]
                if len(middle) >= 2:
                    u_head, u_tail = random.sample(middle, 2)
                    self._move_token_before(tokens, u_head, head_id)
                    self._move_token_after(tokens, u_tail, tail_id)
                elif len(middle) == 1:
                    if random.random() < 0.5:
                        self._move_token_before(tokens, middle[0], head_id)
                    else:
                        self._move_token_after(tokens, middle[0], tail_id)
                else:
                    self._move_token_before(tokens, tail_id, head_id)

        updated = np.array([gene for _, gene in tokens], dtype=os_part.dtype)
        if np.array_equal(updated, os_part):
            return self._op_n5_critical_insert_os(solution, os_part)
        
        return updated

    def _op_n2_swap_os(self, os_part):
        if len(os_part) < 2:
            return os_part

        i = random.randrange(len(os_part))
        diff_indices = [idx for idx, gene in enumerate(os_part) if gene != os_part[i]]
        if not diff_indices:
            return os_part

        j = random.choice(diff_indices)
        os_part[i], os_part[j] = os_part[j], os_part[i]
        return os_part

    def _op_n3_critical_swap_os(self, solution, os_part):
        if len(os_part) < 2:
            return os_part

        crit_idx = self._find_critical_indices(solution, os_part)
        distinct_jobs = {int(os_part[idx]) for idx in crit_idx}
        if len(crit_idx) >= 2 and len(distinct_jobs) >= 2:
            i = random.choice(crit_idx)
            candidates = [idx for idx in crit_idx if os_part[idx] != os_part[i]]
            j = random.choice(candidates)
            os_part[i], os_part[j] = os_part[j], os_part[i]
            return os_part

        if crit_idx:
            i = random.choice(crit_idx)
            diff_indices = [idx for idx, gene in enumerate(os_part) if gene != os_part[i]]
            if diff_indices:
                j = random.choice(diff_indices)
                os_part[i], os_part[j] = os_part[j], os_part[i]
                return os_part

        return self._op_n2_swap_os(os_part)

    def _op_n4_insert_os(self, os_part):
        n = len(os_part)
        if n < 2:
            return os_part

        i, j = sorted(random.sample(range(n), 2))
        for _ in range(5):
            if any(os_part[k] != os_part[j] for k in range(i, j)):
                break
            i, j = sorted(random.sample(range(n), 2))

        os_list = os_part.tolist()
        val = os_list.pop(j)
        os_list.insert(i, val)

        return np.array(os_list, dtype=os_part.dtype)

    def _op_n5_critical_insert_os(self, solution, os_part):
        n = len(os_part)
        if n < 2:
            return os_part

        crit_idx = self._find_critical_indices(solution, os_part)
        if len(crit_idx) >= 2:
            pairs_changing = [
                (a_pos, b_pos)
                for p, a_pos in enumerate(crit_idx)
                for b_pos in crit_idx[p + 1:]
                if any(os_part[k] != os_part[b_pos] for k in range(a_pos, b_pos))
            ]
            if pairs_changing:
                i, j = random.choice(pairs_changing)
                os_list = os_part.tolist()
                val = os_list.pop(j)
                os_list.insert(i, val)
                return np.array(os_list, dtype=os_part.dtype)

        if crit_idx:
            later_crit = [idx for idx in crit_idx if idx > 0 and any(os_part[k] != os_part[idx] for k in range(idx))]
            if later_crit:
                j = random.choice(later_crit)
                valid_i = [i for i in range(j) if any(os_part[k] != os_part[j] for k in range(i, j))]
                i = random.choice(valid_i)
                os_list = os_part.tolist()
                val = os_list.pop(j)
                os_list.insert(i, val)
                return np.array(os_list, dtype=os_part.dtype)

        return self._op_n4_insert_os(os_part)

    def _op_n8_random_ms(self, solution, os_part, ms_part):
        if len(ms_part) == 0:
            return ms_part

        if self._flat_ops:
            all_mutable = [idx for idx, options in enumerate(self._flat_ops) if len(options) > 1]
            if not all_mutable:
                return ms_part
            candidates = self._find_critical_mutable_ms_indices(solution, os_part, all_mutable)
            op_idx = random.choice(candidates)
            n_choices = len(self._flat_ops[op_idx])
            current = int(ms_part[op_idx])
            if 0 <= current < n_choices:
                choice = random.randrange(n_choices - 1)
                ms_part[op_idx] = choice + (choice >= current)
            else:
                ms_part[op_idx] = random.randrange(n_choices)
            return ms_part

        if hasattr(self.problem, "upper_bounds") and hasattr(self.problem, "lower_bounds"):
            mutable = [
                idx for idx in range(len(ms_part))
                if int(self.problem.upper_bounds[self.total_ops + idx])
                > int(self.problem.lower_bounds[self.total_ops + idx])
            ]
            if not mutable:
                return ms_part
            op_idx = random.choice(mutable)
            ub = int(self.problem.upper_bounds[self.total_ops + op_idx])
            lb = int(self.problem.lower_bounds[self.total_ops + op_idx])
            choices = [v for v in range(lb, ub + 1) if v != int(ms_part[op_idx])]
            if choices:
                ms_part[op_idx] = random.choice(choices)

        return ms_part

    def _op_n9_ranking_ms(self, solution, os_part, ms_part):
        if len(ms_part) == 0:
            return ms_part

        if not self._flat_ops:
            return self._op_n8_random_ms(solution, os_part, ms_part)

        all_mutable = [idx for idx, options in enumerate(self._flat_ops) if len(options) > 1]
        if not all_mutable:
            return ms_part

        candidates = self._find_critical_mutable_ms_indices(solution, os_part, all_mutable)
        op_idx = random.choice(candidates)
        options = self._flat_ops[op_idx]
        current = int(ms_part[op_idx])
        alt_indices = [k for k in range(len(options)) if k != current]
        if not alt_indices:
            return ms_part
        if len(alt_indices) == 1:
            ms_part[op_idx] = alt_indices[0]
            return ms_part

        inv_times = np.array([1.0 / max(1e-6, float(options[k].duration)) for k in alt_indices], dtype=float)
        probs = inv_times / inv_times.sum()
        chosen = random.choices(alt_indices, weights=probs.tolist(), k=1)[0]
        ms_part[op_idx] = chosen
        
        return ms_part

    def apply(self, action_id, solution):
        os_part, ms_part = self._split_vector(solution.decision_vector)

        if action_id == 0:
            os_part = self._op_n1_n6_critical_block(solution, os_part)
        elif action_id == 1:
            os_part = self._op_n2_swap_os(os_part)
        elif action_id == 2:
            os_part = self._op_n3_critical_swap_os(solution, os_part)
        elif action_id == 3:
            os_part = self._op_n4_insert_os(os_part)
        elif action_id == 4:
            os_part = self._op_n5_critical_insert_os(solution, os_part)
        elif action_id == 5:
            ms_part = self._op_n8_random_ms(solution, os_part, ms_part)
        elif action_id == 6:
            ms_part = self._op_n9_ranking_ms(solution, os_part, ms_part)
        else:
            raise ValueError(f"Unknown operator index: {action_id}")

        return self._merge_vector(os_part, ms_part)
