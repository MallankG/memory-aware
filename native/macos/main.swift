// Reports the system memory pressure level on standard output, one word per line:
// "normal", "warning" or "critical". A line is written at every change and every half
// second, so each line is also a heartbeat that repeats the current level.
//
// Exits when standard input closes, when its parent is gone, or when the level cannot be
// read. It never reports a level it does not know.

import Darwin
import Dispatch

enum Level: Int32 {
    // The values of NOTE_MEMORYSTATUS_PRESSURE_* and DISPATCH_MEMORYPRESSURE_*.
    case normal = 1
    case warning = 2
    case critical = 4

    var line: String {
        switch self {
        case .normal: return "normal\n"
        case .warning: return "warning\n"
        case .critical: return "critical\n"
        }
    }
}

// The dispatch source reports changes only, and macOS notifies processes one at a time with
// large ones first. Reading the level directly gives the initial value and catches up on a
// late notification.
func kernelLevel() -> Level? {
    var value: Int32 = 0
    var size = MemoryLayout<Int32>.size
    let result = sysctlbyname("kern.memorystatus_vm_pressure_level", &value, &size, nil, 0)
    guard result == 0, size == MemoryLayout<Int32>.size else { return nil }
    return Level(rawValue: value)
}

func report(_ level: Level) {
    let bytes = Array(level.line.utf8)
    if write(STDOUT_FILENO, bytes, bytes.count) != bytes.count {
        _exit(1)
    }
}

func heartbeat() {
    // Orphans are adopted by process 1. This covers a copy of our standard input that was
    // left open in another process.
    if getppid() == 1 {
        _exit(0)
    }
    guard let level = kernelLevel() else { _exit(1) }
    report(level)
}

let queue = DispatchQueue(label: "pressure")

let pressure = DispatchSource.makeMemoryPressureSource(
    eventMask: [.normal, .warning, .critical], queue: queue)
pressure.setEventHandler {
    let event = pressure.data
    if event.contains(.critical) {
        report(.critical)
    } else if event.contains(.warning) {
        report(.warning)
    } else if event.contains(.normal) {
        report(.normal)
    }
}
pressure.activate()

let timer = DispatchSource.makeTimerSource(flags: .strict, queue: queue)
timer.schedule(deadline: .now(), repeating: .milliseconds(500), leeway: .milliseconds(50))
timer.setEventHandler { heartbeat() }
timer.activate()

// The main thread only waits for standard input to close.
var ignored: UInt8 = 0
while true {
    let count = read(STDIN_FILENO, &ignored, 1)
    if count == 0 || (count < 0 && errno != EINTR) {
        _exit(0)
    }
}
