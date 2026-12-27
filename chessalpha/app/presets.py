"""Named parameter sets scoped to a variant and task, independent of each job."""

from uuid import uuid4

from ..training import registry, settings


def manage(home, p):
    kind = p.get("kind")
    if kind not in settings.ALL:
        raise ValueError("未知预设类型")
    path = home / "presets" / (kind + ".json")
    op = p.get("op", "list")
    with registry.exclusive(path.parent):
        book = registry.read(path, {"items": [], "migrated": False})
        items = book["items"]
        target = next((i for i in items if i["id"] == p.get("id")), None)
        if op == "list" or (op == "migrate" and book["migrated"]):
            return items
        if op in ("rename", "replace", "remove") and not target:
            raise ValueError("预设不存在，请刷新")
        if op in ("remove", "replace") and p.get("confirm") is not True:
            raise ValueError("请确认覆盖或删除")
        if op == "remove":
            items.remove(target)
        elif op in ("add", "migrate", "replace", "rename"):
            if op in ("add", "migrate"):
                target = {"id": uuid4().hex}
                items.append(target)
            if op != "replace":
                name = p.get("name", "")
                if op == "migrate":
                    name = "旧版预设"
                    while any(i.get("name") == name for i in items):
                        name += " ·"
                    book["migrated"] = True
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
                    raise ValueError("请填写 1–60 字的预设名")
                if any(
                    i != target and i["name"].casefold() == name.strip().casefold() for i in items
                ):
                    raise ValueError("预设名称重复，请换个名称或选择覆盖")
                target["name"] = name.strip()
            if op != "rename":
                data = p["data"]
                raw = data.get("starts") or ""
                if (
                    not isinstance(raw, str)
                    or len(raw) > 263168
                    or not isinstance(data.get("fields"), dict)
                ):
                    raise ValueError("无效预设")
                fields = {
                    k: v
                    for k, v in data["fields"].items()
                    if k in settings.FIELDS and kind in settings.FIELDS[k]["modes"]
                }
                device = data.get("device", "auto")
                settings.normalize(
                    kind,
                    {
                        **fields,
                        "device": device,
                        "starts": [s.strip() for s in raw.splitlines() if s.strip()]
                        or ["startpos"],
                    },
                )
                target.update(fields=fields, device=device, starts=raw)
        else:
            raise ValueError("未知预设操作")
        registry.write(path, book)
        return items
