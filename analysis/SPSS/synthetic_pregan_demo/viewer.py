"""Package six figures as static image objects in an SPSS Viewer archive."""
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED


def save_viewer(folder, figures):
    if len(figures) != 6:
        raise ValueError("Expected six charts")
    with ZipFile(folder / "six_graphs.spv", "w", ZIP_DEFLATED) as archive:
        for number, (title, png) in enumerate(figures, 1):
            name = f"{number:010}_Imagegeneric.png"
            root = ET.Element("heading", {
                "xmlns": "http://xml.spss.com/spss/viewer/viewer-tree",
                "creator": "Edge AI graph demo", "creator-version": "21",
            })
            ET.SubElement(root, "label").text = "Synthetic PreGAN+ demo"
            item = ET.SubElement(root, "container", visibility="visible")
            ET.SubElement(item, "label").text = f"{number}. {title}"
            ET.SubElement(item, "object", type="unknown", uri=name)
            archive.writestr(name, png)
            archive.writestr(f"outputViewer{number-1:010}_heading.xml",
                             ET.tostring(root, encoding="UTF-8", xml_declaration=True))
        archive.writestr("META-INF/MANIFEST.MF", "allowPivoting=true")
