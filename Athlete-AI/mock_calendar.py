"""A session-only mock calendar with a confirmation and validation boundary."""

from dataclasses import dataclass, field

from scheduler import Scheduler


@dataclass
class MockCalendar:
    days: dict = field(default_factory=dict)

    def save(self, task: Scheduler, blocks, labels, *, confirmed: bool):
        # No model tool can reach this method. Require an explicit UI action and
        # revalidate at save time so a stale or altered draft cannot be committed.
        if confirmed is not True:
            raise ValueError("Confirm the schedule before saving it.")
        validation = task.validate_schedule(blocks)
        if not validation["valid"]:
            raise ValueError("The schedule did not pass validation and was not saved.")

        # Snapshot only the approved calendar entries. There is no external
        # calendar integration, and later edits cannot mutate the saved day.
        rows = sorted(task.commitments + blocks, key=lambda row: row["start"])
        entries = [{**row, "title": labels[row["id"]][0], "category": labels[row["id"]][1]} for row in rows]
        day = task.start.date().isoformat()
        self.days[day] = entries
        return day
