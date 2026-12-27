// Use the same pre-WebView staging as the pinned Serpens dev command.
import { execFileSync } from "node:child_process"
import { stageAssets } from "./node_modules/@serpens-app/cli/src/assets.mjs"
const read =
  "import json; from pathlib import Path; from serpens.config import ProjectConfig; print(json.dumps(ProjectConfig.load(Path('src-serpens').resolve(),mode=None).frontend_settings()))"
const settings = JSON.parse(
  execFileSync("uv", ["run", "--project", "src-serpens", "--locked", "python", "-c", read], {
    encoding: "utf8",
  }),
)
stageAssets(settings.frontendDist, "src-serpens", settings)
