# task-allocation

[![crates.io](https://img.shields.io/crates/v/task-allocation.svg)](https://crates.io/crates/task-allocation)
[![docs.rs](https://img.shields.io/docsrs/task-allocation)](https://docs.rs/task-allocation)
[![CI](https://github.com/sunsided/task-allocation/actions/workflows/ci.yml/badge.svg)](https://github.com/sunsided/task-allocation/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sunsided/task-allocation/graph/badge.svg)](https://codecov.io/gh/sunsided/task-allocation)
[![MSRV](https://img.shields.io/crates/msrv/task-allocation)](https://crates.io/crates/task-allocation)
[![License](https://img.shields.io/crates/l/task-allocation)](https://github.com/sunsided/task-allocation#license)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)

Decentralized multi-agent task allocation in Rust: agents decide among themselves who does which task, exchanging bids whenever they can communicate, without a central authority.

Part of the [planning and search crates](https://planningandsearch.rs/); see also this crate's [overview page](https://planningandsearch.rs/crates/task-allocation/).

## Scope

- Consensus-based bundle algorithm (CBBA) and its variants, converging to conflict-free assignments under delayed and intermittent communication
- Running teams that change: tasks added or retired, agents leaving, without allocating from scratch
- Coupled-constraint CBBA for tasks that depend on or exclude each other, and that must start within limits of each other
- Sequential and combinatorial auctions as baselines
- Task scores from user-supplied costs, such as travel time, deadlines or resource use
- A deterministic simulated network (seeded delays, losses, partitions, hidden-node collisions and slow links between clusters) to test teams on, counting messages, bytes and how many messages changed anything
- Timed routes: a ready-made path score from travel times, service windows and rewards that decay with the finish time
- Greedy bundle construction from marginal gains, with a check for diminishing gains
- Centralized references: the sequential greedy assignment, and the exhaustive optimum for small instances

## Who this is for

- Robot and rover teams, drone swarms and multi-agent simulations that split tasks without a
  central planner, over links that drop and delay messages. CBBA settles on a conflict-free
  assignment from whatever each agent hears, and the seeded network simulator tests that
  before deployment.
- Games and simulations that hand out jobs to workers, units or NPCs, where a job's value
  depends on what the agent already holds. Integer scores and the seeded simulator keep
  runs deterministic.
- Researchers comparing allocation algorithms: CBBA, auctions and sequential greedy run on
  the same valuations, next to an exhaustive optimum for small instances.
- For plain one-to-one assignment with all state in one process, the Hungarian algorithm
  (for example `kuhn_munkres` in the [pathfinding](https://crates.io/crates/pathfinding)
  crate) is enough. Timing constraints between agents fit
  [temporal-control](https://github.com/sunsided/temporal-control), shared resource budgets
  [resource-timeline](https://github.com/sunsided/resource-timeline), and travel costs can
  come from [heuristic-search](https://github.com/sunsided/heuristic-search) or
  [sampling-planning](https://github.com/sunsided/sampling-planning).

## Usage

```sh
cargo add task-allocation
```

A valuation scores what a task is worth to one agent, given the tasks it already holds.
Agents bid with these scores, so a task that does not fit, such as one that would miss its
deadline, scores `None` and gets no bid. Here, a rover works through its bundle one task
after another.

```rust
use task_allocation::Valuation;

/// A task that takes `duration` minutes and must be done `deadline` minutes after the start.
struct Task {
    duration: u64,
    deadline: u64,
    reward: u64,
}

/// A rover that works through its bundle in order.
struct Rover;

impl Valuation<Task> for Rover {
    fn marginal_score(&self, bundle: &[Task], task: &Task) -> Option<u64> {
        let busy_until: u64 = bundle.iter().map(|held| held.duration).sum();

        // Appended last, the task starts once the rover has finished its bundle.
        (busy_until + task.duration <= task.deadline).then_some(task.reward)
    }
}

let survey = Task { duration: 30, deadline: 60, reward: 5 };
let sample = Task { duration: 20, deadline: 40, reward: 8 };

assert_eq!(Rover.marginal_score(&[], &sample), Some(8));

// After the survey, the sample would be done at minute 50, past its deadline.
assert_eq!(Rover.marginal_score(&[survey], &sample), None);
```

Allocation algorithms work on task identifiers. Each agent's valuation looks up what it
needs, and an algorithm returns one bundle per agent. Here, two rovers on a line split three
sites, each going for what is closest to its last stop:

```rust
use task_allocation::{AgentId, TaskId, Valuation, centralized::sequential_greedy};

/// Site positions along the line, in meters.
const SITES: [u64; 3] = [10, 40, 90];

/// A rover that earns 100 per site, minus the distance from its last stop.
struct Rover {
    start: u64,
}

impl Valuation<TaskId> for Rover {
    fn marginal_score(&self, path: &[TaskId], task: &TaskId) -> Option<u64> {
        let from = path.last().map_or(self.start, |last| SITES[last.index()]);

        100_u64.checked_sub(from.abs_diff(SITES[task.index()]))
    }
}

let rovers = [Rover { start: 0 }, Rover { start: 100 }];
let assignment = sequential_greedy(&rovers, SITES.len(), 2);

assert!(assignment.is_conflict_free());
assert_eq!(assignment.holder(TaskId(1)), Some(AgentId(0)));
assert_eq!(assignment.holder(TaskId(2)), Some(AgentId(1)));
```

Decentralized, each rover runs a CBBA agent and exchanges messages with whoever it can
reach. The simulated network here loses a third of all messages and delays the rest by up to
four ticks; the rovers still agree on who does what:

```rust
use task_allocation::cbba::Agent;
use task_allocation::sim::{Network, Simulation};
use task_allocation::{AgentId, TaskId, Valuation};

/// The same rovers as above.
const SITES: [u64; 3] = [10, 40, 90];

struct Rover {
    start: u64,
}

impl Valuation<TaskId> for Rover {
    fn marginal_score(&self, path: &[TaskId], task: &TaskId) -> Option<u64> {
        let from = path.last().map_or(self.start, |last| SITES[last.index()]);

        100_u64.checked_sub(from.abs_diff(SITES[task.index()]))
    }
}

let agents = vec![
    Agent::new(AgentId(0), 2, SITES.len(), 2, Rover { start: 0 }),
    Agent::new(AgentId(1), 2, SITES.len(), 2, Rover { start: 100 }),
];
let network = Network { seed: 1, max_delay: 4, loss_per_mille: 333, ..Network::default() };
let mut simulation = Simulation::new(agents, network);

simulation.run_until_settled(1_000).expect("the rovers agree");

let assignment = simulation.assignment();
assert!(assignment.is_conflict_free());
assert_eq!(assignment.holder(TaskId(2)), Some(AgentId(1)));
```

On real hardware, call `build_bundle` and `message` on every round and pass each message
that arrives to `receive`. Without a simulator to tell when the team is done, an agent can use
`is_locally_settled(span)`: its winners and bids stayed the same for `span` rounds. That is a
heuristic, since a lost message or a partition looks the same as agreement. Agents created with `.with_replan(Replan::Full)` rebuild their
bundles from scratch every round, which costs more computation, and settle on a sequential
greedy assignment: the centralized one, up to the order in which tied gains are resolved.
Agents created with `.with_bid_warping()` cap each bid at the one before it in their bundle,
for scores whose gains grow, such as routes where nearby sites are cheaper together. In
property tests over lossy networks such teams settle; unlike with diminishing gains, there is
no proof of it.

The crate is `no_std`, needs `alloc`, and has no runtime dependencies.

## Examples

Each example pairs the allocation with a sibling crate, without making it a dependency of
this one:

- [`warehouse_grid`](https://github.com/sunsided/task-allocation/blob/main/examples/warehouse_grid.rs):
  robots on a floor plan, with travel times from A* in
  [heuristic-search](https://github.com/sunsided/heuristic-search), agreeing over a lossy
  network.
- [`relay_timing`](https://github.com/sunsided/task-allocation/blob/main/examples/relay_timing.rs):
  rovers' plans checked against a handoff between them as a simple temporal network in
  [temporal-control](https://github.com/sunsided/temporal-control), and reallocated with a
  tighter deadline when they miss it.
- [`drone_battery`](https://github.com/sunsided/task-allocation/blob/main/examples/drone_battery.rs):
  each drone's battery reserve checked inside its valuation with
  [resource-timeline](https://github.com/sunsided/resource-timeline), and a shared uplink
  checked across all drones afterwards.
- [`field_rrt`](https://github.com/sunsided/task-allocation/blob/main/examples/field_rrt.rs):
  travel around an obstacle from RRT* in
  [sampling-planning](https://github.com/sunsided/sampling-planning), comparing CBBA with the
  auctions, sequential greedy and the optimum.

- [`colony_sim`](https://github.com/sunsided/task-allocation/blob/main/examples/colony_sim.rs):
  50 workers and 200 jobs with deadlines, comparing sequential greedy, a sequential auction
  and CBBA, then allocating again when a job appears or a worker leaves.

Run one with `cargo run --release --example warehouse_grid`.

## Minimum supported Rust version

Rust 1.85 (edition 2024). The MSRV applies to the library; tests may need a newer
toolchain. It may be raised in a minor release when a dependency or a language feature
calls for it.

## Contributing

See [CONTRIBUTING.md](https://github.com/sunsided/task-allocation/blob/main/CONTRIBUTING.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/sunsided/task-allocation/blob/main/LICENSE-APACHE))
- MIT license ([LICENSE-MIT](https://github.com/sunsided/task-allocation/blob/main/LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
