// Use the system PDF reader. No intermediate document is written to disk.
import Foundation
import PDFKit

let data = FileHandle.standardInput.readDataToEndOfFile()
guard let pdf = PDFDocument(data: data), !pdf.isLocked, pdf.pageCount <= 20 else { exit(1) }
var pages: [String] = []
for index in 0..<pdf.pageCount {
    guard let text = pdf.page(at: index)?.string,
          !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { exit(2) }
    pages.append(text)
    if pages.joined().utf8.count > 100000 { exit(3) }
}
print(pages.joined(separator: "\n"))
