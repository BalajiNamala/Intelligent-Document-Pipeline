// Test helper for the Windows PDF reader. Arguments: PDF path, output directory, DPI.
using System;
using System.IO;
using System.Threading;
using Windows.Data.Pdf;
using Windows.Foundation;
using Windows.Graphics.Imaging;
using Windows.Storage;

class RenderScan
{
    // The OS supplies per-namespace WinRT metadata even without the Windows SDK.
    static void Wait(IAsyncInfo operation)
    {
        while (operation.Status == AsyncStatus.Started)
            Thread.Sleep(10);
        if (operation.Status != AsyncStatus.Completed)
            throw operation.ErrorCode ?? new IOException("PDF operation was canceled.");
    }

    static T Result<T>(IAsyncOperation<T> operation)
    {
        Wait(operation);
        return operation.GetResults();
    }

    static void Main(string[] args)
    {
        var file = Result(StorageFile.GetFileFromPathAsync(args[0]));
        var document = Result(PdfDocument.LoadFromFileAsync(file));
        var folder = Result(StorageFolder.GetFolderFromPathAsync(args[1]));
        int dpi = int.Parse(args[2]);
        for (uint i = 0; i < document.PageCount; i++)
        {
            var png = Result(folder.CreateFileAsync((i + 1) + ".png"));
            using (var page = document.GetPage(i))
            using (var stream = Result(png.OpenAsync(FileAccessMode.ReadWrite)))
            {
                // Windows reports page sizes in device-independent pixels at 96 DPI.
                var options = new PdfPageRenderOptions {
                    DestinationWidth = (uint)Math.Round(page.Size.Width * dpi / 96),
                    DestinationHeight = (uint)Math.Round(page.Size.Height * dpi / 96),
                    BitmapEncoderId = BitmapEncoder.PngEncoderId
                };
                var render = page.RenderToStreamAsync(stream, options);
                Wait(render);
                render.GetResults();
            }
        }
    }
}
