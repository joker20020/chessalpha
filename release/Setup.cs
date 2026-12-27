using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Windows.Forms;
using System.Threading.Tasks;

class Setup {
    static string Here = AppDomain.CurrentDomain.BaseDirectory;

    static void Extract(Stream input, string destination, bool component) {
        string root = Path.GetFullPath(destination) + Path.DirectorySeparatorChar;
        using (var archive = new ZipArchive(input, ZipArchiveMode.Read)) {
            foreach (var file in archive.Entries) {
                string name = file.FullName;
                if (component && !name.StartsWith("trainer/", StringComparison.Ordinal))
                    throw new InvalidDataException(name);
                if (component) name = name.Substring("trainer/".Length);
                string path = Path.GetFullPath(Path.Combine(root, name));
                if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase) || name.Contains(":"))
                    throw new InvalidDataException(name);
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                file.ExtractToFile(path);
            }
        }
    }

    // A newly extracted executable can still be open for scanning.
    static void Publish(string source, string destination) {
        for (int i = 0; ; i++) {
            try {
                Directory.Move(source, destination);
                return;
            } catch (IOException) {
                if (i >= 40 || Directory.Exists(destination)) throw;
                System.Threading.Thread.Sleep(250);
            }
        }
    }

    static void Install(string root) {
        if (Directory.Exists(root) || File.Exists(root))
            throw new IOException("目标已存在，请选择其他目录。");
        string stage = root + ".new-" + Guid.NewGuid().ToString("N");
        Directory.CreateDirectory(stage);
        try {
            using (var source = Assembly.GetExecutingAssembly().GetManifestResourceStream("desktop.zip"))
                Extract(source, stage, false);
            File.Copy(Application.ExecutablePath, Path.Combine(stage, "Maintenance.exe"));
            Publish(stage, root);
        } finally {
            if (Directory.Exists(stage)) Directory.Delete(stage, true);
        }
    }

    static void Train(string root, string package) {
        if (!File.Exists(Path.Combine(root, "ChessAlpha.exe")) ||
            !File.Exists(Path.Combine(root, "manifest.json")))
            throw new IOException("请先安装 ChessAlpha 桌面端。");
        string target = Path.Combine(root, "trainer");
        string stage = Path.Combine(root, ".tmp-" + Guid.NewGuid().ToString("N"));
        string old = stage + "-old";
        using (var locked = new FileStream(Path.Combine(root, ".component.lock"), FileMode.OpenOrCreate,
                                          FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose))
        using (var source = File.OpenRead(package))
        using (var sha = SHA256.Create()) {
            string hash = BitConverter.ToString(sha.ComputeHash(source)).Replace("-", "").ToLowerInvariant();
            if (hash != Checks.CPU && hash != Checks.CUDA)
                throw new InvalidDataException("组件校验失败，请选择与桌面安装包同一批发布的训练 ZIP 文件。");
            source.Position = 0;
            Directory.CreateDirectory(stage);
            try {
                Extract(source, stage, true);
                if (Directory.Exists(target)) {
                    if (!File.Exists(Path.Combine(target, "flavor.txt")) ||
                        (File.GetAttributes(target) & FileAttributes.ReparsePoint) != 0)
                        throw new IOException("已有同名目录，无法替换。");
                    Publish(target, old);
                }
                try {
                    Publish(stage, target);
                } catch {
                    if (Directory.Exists(old)) Publish(old, target);
                    throw;
                }
                if (Directory.Exists(old)) Directory.Delete(old, true);
            } finally {
                if (Directory.Exists(stage)) Directory.Delete(stage, true);
            }
        }
    }

    static void Interactive(bool component) {
        string root = Here;
        string package = null;
        if (component) {
            using (var dialog = new OpenFileDialog { Title = "选择 CPU 或 CUDA 训练组件",
                    Filter = "ChessAlpha 训练组件|ChessAlpha-Train-*.zip|ZIP|*.zip" }) {
                if (dialog.ShowDialog() != DialogResult.OK) return;
                package = dialog.FileName;
            }
        } else {
            using (var dialog = new FolderBrowserDialog {
                    Description = "选择安装位置，将在此新建 ChessAlpha 子目录。建议使用较短的本地路径。",
                    SelectedPath = Here }) {
                if (dialog.ShowDialog() != DialogResult.OK) return;
                root = Path.Combine(dialog.SelectedPath, "ChessAlpha");
            }
        }
        using (var progress = new Form { Text = "ChessAlpha", Width = 400, Height = 120,
                    ControlBox = false, StartPosition = FormStartPosition.CenterScreen }) {
            progress.Controls.Add(new Label { Dock = DockStyle.Fill, Padding = new Padding(16),
                Text = component ? "正在校验并安装训练组件，完成前请勿关闭应用。" : "正在安装桌面端…" });
            progress.Controls.Add(new ProgressBar { Dock = DockStyle.Bottom, Style = ProgressBarStyle.Marquee });
            Exception error = null;
            progress.Shown += async delegate {
                try {
                    await Task.Run(() => { if (component) Train(root, package); else Install(root); });
                } catch (Exception ex) { error = ex; }
                progress.Close();
            };
            progress.ShowDialog();
            if (error != null) throw error;
        }
        MessageBox.Show(component ? "训练组件已安装，请返回训练面板。" :
            "安装完成。打开以下文件启动桌面端，在训练面板安装可选组件。\n" +
            Path.Combine(root, "ChessAlpha.exe"), "ChessAlpha");
    }

    [STAThread]
    static int Main(string[] args) {
        bool gui = args.Length == 0 || (args.Length == 1 && args[0] == "--components");
        try {
            if (gui) {
                Application.EnableVisualStyles();
                Interactive(args.Length == 1 || File.Exists(Path.Combine(Here, "manifest.json")));
            } else if (args.Length == 2 && args[0] == "--install") {
                Install(Path.GetFullPath(args[1]));
            } else if (args.Length == 3 && args[0] == "--train") {
                Train(Path.GetFullPath(args[1]), args[2]);
            } else return 2;
            return 0;
        } catch (Exception e) {
            if (gui) MessageBox.Show(e.Message, "ChessAlpha", MessageBoxButtons.OK, MessageBoxIcon.Error);
            else Console.Error.WriteLine(e);
            return 1;
        }
    }
}
