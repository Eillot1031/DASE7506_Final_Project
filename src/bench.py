"""In-memory workbench. Only registered tools can touch state during a run."""
from dataclasses import dataclass


class BenchError(ValueError):
    pass


def find_item(state, name):
    """Resolve only exact inventory names; IDs are opaque."""
    for item_id, item in state["items"].items():
        if name.strip().casefold() == item["name"].casefold():
            return {"item_id": item_id, "name": item["name"]}
    raise BenchError("Unknown item name. Use its full inventory name.")


def item_at(state, item_id):
    if item_id not in state["items"]:
        raise BenchError("Unknown item_id. A valid inventory ID is required.")
    return state["items"][item_id]


def tray_at(state, tray_id):
    if tray_id.upper() not in state["trays"]:
        raise BenchError("Unknown tray_id. Use A, B, or C.")
    return state["trays"][tray_id.upper()]


def move_item(state, item_id, tray_id):
    item = item_at(state, item_id)
    tray_at(state, tray_id)
    item["tray"] = tray_id.upper()
    return {"item_id": item_id, "tray_id": item["tray"]}


def label_item(state, item_id, label):
    item = item_at(state, item_id)
    item["label"] = label
    return {"item_id": item_id, "label": label}


def move_tray(state, tray_id, location):
    tray = tray_at(state, tray_id)
    if location not in ("bench", "rack", "cart"):
        raise BenchError("Unknown location. Use bench, rack, or cart.")
    tray["location"] = location
    return {"tray_id": tray_id.upper(), "location": location}


def inspect_item(state, item_id):
    return dict(item_at(state, item_id))


def list_items(state, tray_id):
    tray_at(state, tray_id)
    return sorted(item["name"] for item in state["items"].values()
                  if item["tray"] == tray_id.upper())


def inspect_tray(state, tray_id):
    return dict(tray_at(state, tray_id))


def label_tray(state, tray_id, label):
    tray_at(state, tray_id)["label"] = label
    return {"tray_id": tray_id.upper(), "label": label}


def count_items(state, tray_id):
    return {"count": len(list_items(state, tray_id))}


def swap_items(state, first_id, second_id):
    first, second = item_at(state, first_id), item_at(state, second_id)
    first["tray"], second["tray"] = second["tray"], first["tray"]
    return {first_id: first["tray"], second_id: second["tray"]}


def find_tray(state, label):
    for tray_id, tray in state["trays"].items():
        if label.casefold() == tray["label"].casefold():
            return {"tray_id": tray_id}
    raise BenchError("Unknown tray label.")


def clear_item_label(state, item_id):
    item_at(state, item_id)["label"] = ""
    return {"item_id": item_id, "label": ""}


def rename_item(state, item_id, new_name):
    item = item_at(state, item_id)
    if any(other["name"].casefold() == new_name.casefold()
           for other_id, other in state["items"].items() if other_id != item_id):
        raise BenchError("Name is already in use.")
    item["name"] = new_name
    return {"item_id": item_id, "name": new_name}


def reserve_tray(state, tray_id, note):
    tray_at(state, tray_id)["reservation"] = note
    return {"tray_id": tray_id.upper(), "reservation": note}


def locate_tray(state, tray_id):
    return {"location": tray_at(state, tray_id)["location"]}


def search_labels(state, word):
    return sorted(item["name"] for item in state["items"].values()
                  if word.casefold() in item["label"].casefold())


@dataclass(frozen=True)
class Tool:
    fn: object
    description: str
    arguments: tuple[tuple[str, str], ...]

    @property
    def name(self):
        return self.fn.__name__

    def schema(self):
        return {"name": self.name, "description": self.description,
                "arguments": {key: "string. " + help_text for key, help_text in self.arguments}}

    def execute(self, state, arguments):
        if type(arguments) is not dict or set(arguments) != {key for key, _ in self.arguments}:
            raise BenchError("Expected exactly these arguments: " + ", ".join(key for key, _ in self.arguments))
        for key, value in arguments.items():
            if type(value) is not str or not value.strip():
                raise BenchError(f"{key} must be a nonempty string.")
        return self.fn(state, **arguments)


ITEM = ("item_id", "Opaque item ID returned by inventory lookup.")
TRAY = ("tray_id", "Tray letter A, B, or C.")
LABEL = ("label", "Exact label text.")
CATALOG = (
    Tool(find_item, "Find an item by inventory name and return the item ID. Use to look up an object before changing it.", (
        ("name", "Full inventory name, such as blue sample holder."),)),
    Tool(move_item, "Move or transfer one item to a different tray.", (ITEM, TRAY)),
    Tool(label_item, "Attach or replace a label or tag on one item.", (ITEM, LABEL)),
    Tool(move_tray, "Move an entire tray and its contents to a bench, rack, or cart.", (
        TRAY, ("location", "bench, rack, or cart."))),
    Tool(inspect_item, "Read an item record by ID, including name, label, and tray.", (ITEM,)),
    Tool(list_items, "List item names in a tray, alphabetically.", (TRAY,)),
    Tool(inspect_tray, "Read a tray record including location, label, and reservation.", (TRAY,)),
    Tool(label_tray, "Set the label on a tray itself.", (TRAY, LABEL)),
    Tool(count_items, "Count items in a tray without listing the objects.", (TRAY,)),
    Tool(swap_items, "Swap the trays of two items by ID.", (
        ("first_id", "First opaque item ID."), ("second_id", "Second opaque item ID."))),
    Tool(find_tray, "Find a tray by matching its label and return the tray ID.", (LABEL,)),
    Tool(clear_item_label, "Clear the label or tag on an item by ID.", (ITEM,)),
    Tool(rename_item, "Change an item's inventory name while keeping its label and tray.", (
        ITEM, ("new_name", "New full inventory name."))),
    Tool(reserve_tray, "Set a reservation note for a tray.", (TRAY, ("note", "Exact note text."))),
    Tool(locate_tray, "Find where a tray is currently located.", (TRAY,)),
    Tool(search_labels, "Search existing item label text and return matching item names.", (
        ("word", "Substring to search for."),)),
)
