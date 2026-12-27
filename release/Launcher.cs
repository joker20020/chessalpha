using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;

class Launcher {
    [STAThread]
    static int Main(string[] args) {
        try {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string options = "";
            if (args.Length == 2 && args[0] == "--verify") {
                options = " --verify --report \"" + Path.GetFullPath(args[1]) + "\"";
            } else if (args.Length != 0) return 2;
            var info = new ProcessStartInfo(Path.Combine(root, "runtime", "pythonw.exe"), "-I -B -m launch" + options);
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            using (var worker = Process.Start(info)) {
                worker.WaitForExit();
                return worker.ExitCode;
            }
        } catch (Exception e) {
            MessageBox.Show(e.Message, "ChessAlpha");
            return 1;
        }
    }
}
