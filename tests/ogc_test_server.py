"""
Minimal local OGC web service used by the source connector tests.

Serves an OGC API Features landing page, conformance, collections and paged
GeoJSON items, plus a tiny WFS 1.1.0 endpoint (GetCapabilities,
DescribeFeatureType, GetFeature in GML 3.1.1). Run as a separate process
(pyogrio holds the GIL while GDAL reads, so an in-process server thread
would deadlock):

    python tests/ogc_test_server.py [N_FEATURES]

The first line printed on stdout is ``PORT <n>``.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse



def _features(n):
    return [
        {
            "type": "Feature",
            "id": i,
            "properties": {"name": f"pt{i}", "val": i},
            "geometry": {"type": "Point", "coordinates": [float(i % 10), float(i // 10)]},
        }
        for i in range(n)
    ]


FEATURES = _features(25)  # replaced in main() from argv
ROADS = [
    {"name": "a", "lanes": 2, "coords": [(0.0, 0.0), (1.0, 1.0)]},
    {"name": "b", "lanes": 4, "coords": [(1.0, 1.0), (2.0, 0.5)]},
]

WFS_CAPS = """<?xml version="1.0" encoding="UTF-8"?>
<wfs:WFS_Capabilities version="1.1.0"
  xmlns:wfs="http://www.opengis.net/wfs" xmlns:ows="http://www.opengis.net/ows"
  xmlns:ogc="http://www.opengis.net/ogc" xmlns:xlink="http://www.w3.org/1999/xlink"
  xmlns:geolint="http://geolint.test">
  <ows:ServiceIdentification><ows:Title>test</ows:Title>
    <ows:ServiceType>WFS</ows:ServiceType><ows:ServiceTypeVersion>1.1.0</ows:ServiceTypeVersion>
  </ows:ServiceIdentification>
  <ows:OperationsMetadata>
    <ows:Operation name="GetCapabilities"><ows:DCP><ows:HTTP><ows:Get xlink:href="{base}/wfs?"/></ows:HTTP></ows:DCP></ows:Operation>
    <ows:Operation name="DescribeFeatureType"><ows:DCP><ows:HTTP><ows:Get xlink:href="{base}/wfs?"/></ows:HTTP></ows:DCP></ows:Operation>
    <ows:Operation name="GetFeature"><ows:DCP><ows:HTTP><ows:Get xlink:href="{base}/wfs?"/></ows:HTTP></ows:DCP></ows:Operation>
  </ows:OperationsMetadata>
  <wfs:FeatureTypeList>
    <wfs:FeatureType>
      <wfs:Name>geolint:roads</wfs:Name><wfs:Title>roads</wfs:Title>
      <wfs:DefaultSRS>urn:ogc:def:crs:EPSG::4326</wfs:DefaultSRS>
      <ows:WGS84BoundingBox><ows:LowerCorner>0 0</ows:LowerCorner><ows:UpperCorner>2 1</ows:UpperCorner></ows:WGS84BoundingBox>
    </wfs:FeatureType>
  </wfs:FeatureTypeList>
</wfs:WFS_Capabilities>
"""

WFS_XSD = """<?xml version="1.0" encoding="UTF-8"?>
<xsd:schema xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:gml="http://www.opengis.net/gml"
  xmlns:geolint="http://geolint.test" targetNamespace="http://geolint.test"
  elementFormDefault="qualified">
  <xsd:import namespace="http://www.opengis.net/gml" schemaLocation="http://schemas.opengis.net/gml/3.1.1/base/gml.xsd"/>
  <xsd:complexType name="roadsType">
    <xsd:complexContent><xsd:extension base="gml:AbstractFeatureType"><xsd:sequence>
      <xsd:element name="name" type="xsd:string" minOccurs="0"/>
      <xsd:element name="lanes" type="xsd:int" minOccurs="0"/>
      <xsd:element name="geom" type="gml:LineStringPropertyType" minOccurs="0"/>
    </xsd:sequence></xsd:extension></xsd:complexContent>
  </xsd:complexType>
  <xsd:element name="roads" type="geolint:roadsType" substitutionGroup="gml:_Feature"/>
</xsd:schema>
"""


def _wfs_features(max_features=None):
    members = []
    rows = ROADS if max_features is None else ROADS[:max_features]
    for i, road in enumerate(rows):
        pos = " ".join(f"{y} {x}" for x, y in road["coords"])  # EPSG:4326 lat/lon order
        members.append(
            f'<gml:featureMember><geolint:roads gml:id="roads.{i}">'
            f'<geolint:name>{road["name"]}</geolint:name>'
            f'<geolint:lanes>{road["lanes"]}</geolint:lanes>'
            f'<geolint:geom><gml:LineString srsName="urn:ogc:def:crs:EPSG::4326">'
            f'<gml:posList>{pos}</gml:posList></gml:LineString></geolint:geom>'
            f'</geolint:roads></gml:featureMember>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs" '
        'xmlns:gml="http://www.opengis.net/gml" xmlns:geolint="http://geolint.test" '
        f'numberOfFeatures="{len(rows)}">' + "".join(members) + "</wfs:FeatureCollection>"
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, body, ctype="application/json", status=200):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: C901
        url = urlparse(self.path)
        query = {k.lower(): v[0] for k, v in parse_qs(url.query).items()}
        base = f"http://{self.headers['Host']}"
        path = url.path.rstrip("/")

        if path == "/wfs":
            request = query.get("request", "").lower()
            if request == "getcapabilities":
                return self._send(WFS_CAPS.replace("{base}", base), "text/xml")
            if request == "describefeaturetype":
                return self._send(WFS_XSD, "text/xml")
            if request == "getfeature":
                if query.get("resulttype", "").lower() == "hits":
                    return self._send(
                        '<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs" '
                        f'numberOfFeatures="{len(ROADS)}"/>', "text/xml")
                mf = query.get("maxfeatures")
                return self._send(_wfs_features(int(mf) if mf else None), "text/xml")
            return self._send("unsupported", "text/plain", 400)

        if path == "":
            return self._send({
                "title": "GeoLint test OGC API",
                "links": [
                    {"href": base + "/", "rel": "self", "type": "application/json"},
                    {"href": base + "/conformance", "rel": "conformance",
                     "type": "application/json"},
                    {"href": base + "/collections", "rel": "data",
                     "type": "application/json"},
                ],
            })
        if path == "/conformance":
            return self._send({"conformsTo": [
                "http://www.opengis.net/spec/ogcapi-features-1/1.0/conf/core",
                "http://www.opengis.net/spec/ogcapi-features-1/1.0/conf/geojson",
            ]})
        colls = {
            cid: {
                "id": cid, "title": cid,
                "links": [{"href": f"{base}/collections/{cid}/items", "rel": "items",
                           "type": "application/geo+json"}],
                "extent": {"spatial": {"bbox": [[0, 0, 10, 10]]}},
            }
            for cid in ("pts", "pts2")
        }
        if path == "/collections":
            return self._send({"collections": list(colls.values()), "links": []})
        for cid in colls:
            if path == f"/collections/{cid}":
                return self._send(colls[cid])
            if path == f"/collections/{cid}/items":
                limit = int(query.get("limit", "10"))
                offset = int(query.get("offset", "0"))
                feats = FEATURES[offset:offset + limit]
                links = []
                if offset + limit < len(FEATURES):
                    links.append({
                        "href": f"{base}/collections/{cid}/items?limit={limit}"
                                f"&offset={offset + limit}",
                        "rel": "next", "type": "application/geo+json",
                    })
                return self._send({
                    "type": "FeatureCollection", "features": feats,
                    "numberMatched": len(FEATURES), "numberReturned": len(feats),
                    "links": links,
                }, "application/geo+json")
        if path == "/not-geojson/collections/x/items":
            return self._send({"hello": "world"})
        return self._send({"error": "not found"}, status=404)


def start_server(n_features: int = 25):
    """
    Start this server in a subprocess.

    Returns (process, base_url). Call ``process.terminate()`` when done.
    """
    import subprocess

    proc = subprocess.Popen(
        [sys.executable, __file__, str(n_features)],
        stdout=subprocess.PIPE, text=True,
    )
    line = proc.stdout.readline().split()
    if len(line) != 2 or line[0] != "PORT":
        proc.terminate()
        raise RuntimeError("OGC test server failed to start")
    return proc, f"http://127.0.0.1:{line[1]}"


def main():
    global FEATURES
    if len(sys.argv) > 1:
        FEATURES = _features(int(sys.argv[1]))
    server =ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    print(f"PORT {server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        pass


if __name__ == "__main__":
    main()
