"""Optional CPU-only counters for the synchronous large-model runner."""

import csv
from collections import Counter


class LargeBatchStats:
    def __init__(self, runner):
        from vllm.forward_context import get_forward_context

        self.rows = []
        self.capture_limit = runner.cudagraph_dispatcher.compilation_config.max_cudagraph_capture_size
        execute = runner.execute_model
        forward = runner._model_forward

        def measure(batch, *args, **kwargs):
            self.positions = batch.total_num_scheduled_tokens
            return execute(batch, *args, **kwargs)

        def measure_forward(*args, **kwargs):
            # Only a real forward reaches this point. Cleanup has no batch.
            ctx = get_forward_context()
            self.rows.append((
                runner.input_batch.num_reqs,
                self.positions,
                ctx.batch_descriptor.num_tokens,
                ctx.cudagraph_runtime_mode.name,
            ))
            return forward(*args, **kwargs)

        runner.execute_model = measure
        runner._model_forward = measure_forward

    def summary(self, output_tokens):
        calls = len(self.rows)
        return {
            "capture_limit": self.capture_limit,
            "forwards": calls,
            "positions": sum(row[1] for row in self.rows),
            "forwards_per_1k_output": 1000 * calls / output_tokens,
            "mean_requests": sum(row[0] for row in self.rows) / calls if calls else None,
            "mean_positions": sum(row[1] for row in self.rows) / calls if calls else None,
            "graph_modes": dict(Counter(row[3] for row in self.rows)),
        }

    def save(self, path):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("requests", "positions", "padded_positions", "graph_mode"))
            writer.writerows(self.rows)
