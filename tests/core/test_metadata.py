"""Tests for ISO 19115/19139, ISO 19115-3 and FGDC metadata checks (geolint.core.metadata)."""

import xml.etree.ElementTree as ET

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from geolint.core.config import Config, DEFAULT_SEVERITIES
from geolint.core.findings import collect_findings, exit_code
from geolint.core.metadata import (
    bbox_problems,
    check_metadata,
    data_bounds_wgs84,
    detect_standard,
    generate_metadata,
    is_placeholder,
    parse_epsg,
    parse_fgdc_date,
    parse_iso_date,
)

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

ISO_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<gmd:MD_Metadata xmlns:gmd="http://www.isotc211.org/2005/gmd"
                 xmlns:gco="http://www.isotc211.org/2005/gco"
                 xmlns:gmx="http://www.isotc211.org/2005/gmx">
  <gmd:fileIdentifier><gco:CharacterString>{file_id}</gco:CharacterString></gmd:fileIdentifier>
  <gmd:language><gmd:LanguageCode codeList="x#LanguageCode" codeListValue="{lang}">{lang}</gmd:LanguageCode></gmd:language>
  <gmd:contact>
    <gmd:CI_ResponsibleParty>
      <gmd:organisationName><gco:CharacterString>{org}</gco:CharacterString></gmd:organisationName>
      <gmd:contactInfo><gmd:CI_Contact><gmd:address><gmd:CI_Address>
        <gmd:electronicMailAddress><gco:CharacterString>{email}</gco:CharacterString></gmd:electronicMailAddress>
      </gmd:CI_Address></gmd:address></gmd:CI_Contact></gmd:contactInfo>
      <gmd:role><gmd:CI_RoleCode codeList="x#CI_RoleCode" codeListValue="pointOfContact"/></gmd:role>
    </gmd:CI_ResponsibleParty>
  </gmd:contact>
  <gmd:dateStamp><gco:Date>{stamp}</gco:Date></gmd:dateStamp>
  <gmd:spatialRepresentationInfo><gmd:MD_VectorSpatialRepresentation><gmd:geometricObjects>
    <gmd:MD_GeometricObjects><gmd:geometricObjectCount><gco:Integer>{count}</gco:Integer></gmd:geometricObjectCount></gmd:MD_GeometricObjects>
  </gmd:geometricObjects></gmd:MD_VectorSpatialRepresentation></gmd:spatialRepresentationInfo>
  <gmd:referenceSystemInfo><gmd:MD_ReferenceSystem><gmd:referenceSystemIdentifier><gmd:RS_Identifier>
    <gmd:code><gmx:Anchor xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="http://www.opengis.net/def/crs/EPSG/0/{epsg}">{crs_code}</gmx:Anchor></gmd:code>
  </gmd:RS_Identifier></gmd:referenceSystemIdentifier></gmd:MD_ReferenceSystem></gmd:referenceSystemInfo>
  <gmd:identificationInfo>
    <gmd:MD_DataIdentification>
      <gmd:citation><gmd:CI_Citation>
        <gmd:title><gco:CharacterString>{title}</gco:CharacterString></gmd:title>
        <gmd:date><gmd:CI_Date>
          <gmd:date><gco:Date>{date}</gco:Date></gmd:date>
          <gmd:dateType><gmd:CI_DateTypeCode codeList="x" codeListValue="creation"/></gmd:dateType>
        </gmd:CI_Date></gmd:date>
      </gmd:CI_Citation></gmd:citation>
      <gmd:abstract><gco:CharacterString>{abstract}</gco:CharacterString></gmd:abstract>
      <gmd:descriptiveKeywords><gmd:MD_Keywords>
        <gmd:keyword><gco:CharacterString>roads</gco:CharacterString></gmd:keyword>
      </gmd:MD_Keywords></gmd:descriptiveKeywords>
      <gmd:resourceConstraints><gmd:MD_LegalConstraints>
        <gmd:accessConstraints><gmd:MD_RestrictionCode codeList="x" codeListValue="otherRestrictions"/></gmd:accessConstraints>
        <gmd:otherConstraints><gco:CharacterString>CC-BY-4.0</gco:CharacterString></gmd:otherConstraints>
      </gmd:MD_LegalConstraints></gmd:resourceConstraints>
      <gmd:language><gmd:LanguageCode codeList="x" codeListValue="eng"/></gmd:language>
      <gmd:topicCategory><gmd:MD_TopicCategoryCode>{topic}</gmd:MD_TopicCategoryCode></gmd:topicCategory>
      <gmd:extent><gmd:EX_Extent><gmd:geographicElement><gmd:EX_GeographicBoundingBox>
        <gmd:westBoundLongitude><gco:Decimal>{west}</gco:Decimal></gmd:westBoundLongitude>
        <gmd:eastBoundLongitude><gco:Decimal>{east}</gco:Decimal></gmd:eastBoundLongitude>
        <gmd:southBoundLatitude><gco:Decimal>{south}</gco:Decimal></gmd:southBoundLatitude>
        <gmd:northBoundLatitude><gco:Decimal>{north}</gco:Decimal></gmd:northBoundLatitude>
      </gmd:EX_GeographicBoundingBox></gmd:geographicElement></gmd:EX_Extent></gmd:extent>
    </gmd:MD_DataIdentification>
  </gmd:identificationInfo>
  <gmd:distributionInfo><gmd:MD_Distribution><gmd:distributionFormat><gmd:MD_Format>
    <gmd:name><gco:CharacterString>GeoPackage</gco:CharacterString></gmd:name>
    <gmd:version gco:nilReason="unknown"/>
  </gmd:MD_Format></gmd:distributionFormat></gmd:MD_Distribution></gmd:distributionInfo>
  <gmd:dataQualityInfo><gmd:DQ_DataQuality><gmd:lineage><gmd:LI_Lineage>
    <gmd:statement><gco:CharacterString>Digitized from survey sheets.</gco:CharacterString></gmd:statement>
  </gmd:LI_Lineage></gmd:lineage></gmd:DQ_DataQuality></gmd:dataQualityInfo>
</gmd:MD_Metadata>
"""

ISO_DEFAULTS = dict(
    file_id='3f2504e0-4f89-11d3-9a0c-0305e82c3301', lang='eng', org='Survey Office',
    email='data@example.org', stamp='2024-05-01', count=3, epsg=4326, crs_code='EPSG:4326',
    title='Roads', date='2024-04-30T10:00:00Z', abstract='Road centrelines.', topic='transportation',
    west=0, east=10, south=0, north=10,
)


def write_iso(tmp_path, name='iso.xml', **overrides):
    values = {**ISO_DEFAULTS, **overrides}
    path = tmp_path / name
    path.write_text(ISO_TEMPLATE.format(**values), encoding='utf-8')
    return path


ISO3_XML = """<?xml version="1.0" encoding="UTF-8"?>
<mdb:MD_Metadata xmlns:mdb="http://standards.iso.org/iso/19115/-3/mdb/2.0"
    xmlns:cit="http://standards.iso.org/iso/19115/-3/cit/2.0"
    xmlns:mri="http://standards.iso.org/iso/19115/-3/mri/1.0"
    xmlns:mcc="http://standards.iso.org/iso/19115/-3/mcc/1.0"
    xmlns:gex="http://standards.iso.org/iso/19115/-3/gex/1.0"
    xmlns:lan="http://standards.iso.org/iso/19115/-3/lan/1.0"
    xmlns:mrs="http://standards.iso.org/iso/19115/-3/mrs/1.0"
    xmlns:mrl="http://standards.iso.org/iso/19115/-3/mrl/2.0"
    xmlns:mrd="http://standards.iso.org/iso/19115/-3/mrd/1.0"
    xmlns:mco="http://standards.iso.org/iso/19115/-3/mco/1.0"
    xmlns:gco="http://standards.iso.org/iso/19115/-3/gco/1.0">
  <mdb:metadataIdentifier><mcc:MD_Identifier><mcc:code><gco:CharacterString>a0b1c2d3-e4f5-4a6b-8c7d-9e0f1a2b3c4d</gco:CharacterString></mcc:code></mcc:MD_Identifier></mdb:metadataIdentifier>
  <mdb:defaultLocale><lan:PT_Locale><lan:language><lan:LanguageCode codeList="x" codeListValue="fra"/></lan:language></lan:PT_Locale></mdb:defaultLocale>
  <mdb:contact><cit:CI_Responsibility>
    <cit:role><cit:CI_RoleCode codeList="x" codeListValue="pointOfContact"/></cit:role>
    <cit:party><cit:CI_Organisation>
      <cit:name><gco:CharacterString>IGN</gco:CharacterString></cit:name>
      <cit:contactInfo><cit:CI_Contact><cit:address><cit:CI_Address>
        <cit:electronicMailAddress><gco:CharacterString>contact@ign.example</gco:CharacterString></cit:electronicMailAddress>
      </cit:CI_Address></cit:address></cit:CI_Contact></cit:contactInfo>
    </cit:CI_Organisation></cit:party>
  </cit:CI_Responsibility></mdb:contact>
  <mdb:dateInfo><cit:CI_Date><cit:date><gco:DateTime>2024-01-02T03:04:05</gco:DateTime></cit:date>
    <cit:dateType><cit:CI_DateTypeCode codeList="x" codeListValue="creation"/></cit:dateType></cit:CI_Date></mdb:dateInfo>
  <mdb:referenceSystemInfo><mrs:MD_ReferenceSystem><mrs:referenceSystemIdentifier><mcc:MD_Identifier>
    <mcc:code><gco:CharacterString>2154</gco:CharacterString></mcc:code>
    <mcc:codeSpace><gco:CharacterString>EPSG</gco:CharacterString></mcc:codeSpace>
  </mcc:MD_Identifier></mrs:referenceSystemIdentifier></mrs:MD_ReferenceSystem></mdb:referenceSystemInfo>
  <mdb:identificationInfo><mri:MD_DataIdentification>
    <mri:citation><cit:CI_Citation>
      <cit:title><gco:CharacterString>Communes</gco:CharacterString></cit:title>
      <cit:date><cit:CI_Date><cit:date><gco:Date>2023-12-31</gco:Date></cit:date></cit:CI_Date></cit:date>
    </cit:CI_Citation></mri:citation>
    <mri:abstract><gco:CharacterString>Administrative units.</gco:CharacterString></mri:abstract>
    <mri:topicCategory><mri:MD_TopicCategoryCode>boundaries</mri:MD_TopicCategoryCode></mri:topicCategory>
    <mri:extent><gex:EX_Extent><gex:geographicElement><gex:EX_GeographicBoundingBox>
      <gex:westBoundLongitude><gco:Decimal>-5.2</gco:Decimal></gex:westBoundLongitude>
      <gex:eastBoundLongitude><gco:Decimal>9.6</gco:Decimal></gex:eastBoundLongitude>
      <gex:southBoundLatitude><gco:Decimal>41.3</gco:Decimal></gex:southBoundLatitude>
      <gex:northBoundLatitude><gco:Decimal>51.1</gco:Decimal></gex:northBoundLatitude>
    </gex:EX_GeographicBoundingBox></gex:geographicElement></gex:EX_Extent></mri:extent>
    <mri:descriptiveKeywords><mri:MD_Keywords><mri:keyword><gco:CharacterString>commune</gco:CharacterString></mri:keyword></mri:MD_Keywords></mri:descriptiveKeywords>
    <mri:resourceConstraints><mco:MD_LegalConstraints><mco:useLimitation><gco:CharacterString>Licence Ouverte</gco:CharacterString></mco:useLimitation></mco:MD_LegalConstraints></mri:resourceConstraints>
  </mri:MD_DataIdentification></mdb:identificationInfo>
  <mdb:distributionInfo><mrd:MD_Distribution><mrd:distributionFormat><mrd:MD_Format>
    <mrd:formatSpecificationCitation><cit:CI_Citation><cit:title><gco:CharacterString>Shapefile</gco:CharacterString></cit:title></cit:CI_Citation></mrd:formatSpecificationCitation>
  </mrd:MD_Format></mrd:distributionFormat></mrd:MD_Distribution></mdb:distributionInfo>
  <mdb:resourceLineage><mrl:LI_Lineage><mrl:statement><gco:CharacterString>From cadastre.</gco:CharacterString></mrl:statement></mrl:LI_Lineage></mdb:resourceLineage>
</mdb:MD_Metadata>
"""

FGDC_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<metadata>
  <idinfo>
    <citation><citeinfo>
      <origin>State GIS Office</origin>
      <pubdate>{pubdate}</pubdate>
      <title>{title}</title>
    </citeinfo></citation>
    <descript>
      <abstract>Parcels.</abstract>
      <purpose>Tax mapping.</purpose>
    </descript>
    <timeperd><timeinfo>{timeinfo}</timeinfo><current>ground condition</current></timeperd>
    <status><progress>{progress}</progress><update>Annually</update></status>
    <spdom><bounding>
      <westbc>{west}</westbc><eastbc>{east}</eastbc><northbc>{north}</northbc><southbc>{south}</southbc>
    </bounding></spdom>
    <keywords><theme><themekt>None</themekt><themekey>parcels</themekey></theme></keywords>
    <accconst>None</accconst>
    <useconst>None</useconst>
  </idinfo>
  <spdoinfo><direct>Vector</direct><ptvctinf><sdtsterm><sdtstype>G-polygon</sdtstype><ptvctcnt>{count}</ptvctcnt></sdtsterm></ptvctinf></spdoinfo>
  <spref><horizsys>{horizsys}</horizsys></spref>
  <metainfo>
    <metd>{metd}</metd>
    <metc><cntinfo><cntorgp><cntorg>State GIS Office</cntorg></cntorgp><cntemail>{email}</cntemail></cntinfo></metc>
    <metstdn>FGDC Content Standard for Digital Geospatial Metadata</metstdn>
    <metstdv>FGDC-STD-001-1998</metstdv>
  </metainfo>
</metadata>
"""

FGDC_DEFAULTS = dict(
    pubdate='20240115', title='Parcels', progress='Complete',
    timeinfo='<rngdates><begdate>20200101</begdate><enddate>20231231</enddate></rngdates>',
    west=-100, east=-90, north=45, south=40, count=3, metd='20240201', email='gis@state.example',
    horizsys='<geograph><latres>0.0001</latres><longres>0.0001</longres><geogunit>Decimal degrees</geogunit></geograph>',
)


def write_fgdc(tmp_path, name='fgdc.xml', **overrides):
    values = {**FGDC_DEFAULTS, **overrides}
    path = tmp_path / name
    path.write_text(FGDC_TEMPLATE.format(**values), encoding='utf-8')
    return path


def statuses(report):
    return {cid: r['status'] for cid, r in report['checks'].items()}


def failing(report):
    return {cid for cid, r in report['checks'].items() if r['status'] in ('fail', 'error')}


@pytest.fixture
def points_gpkg(tmp_path):
    gdf = gpd.GeoDataFrame({'id': [1, 2, 3], 'name': ['a', 'b', 'c']},
                           geometry=[Point(1, 1), Point(5, 5), Point(9, 9)], crs='EPSG:4326')
    path = tmp_path / 'points.gpkg'
    gdf.to_file(path)
    return path


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class TestHelpers:
    @pytest.mark.parametrize('value,ok', [
        ('2024', True), ('2024-05', True), ('2024-05-01', True), ('2024-05-01T10:20:30Z', True),
        ('2024-05-01T10:20:30.5+02:00', True), ('2024-13-01', False), ('2024-02-30', False),
        ('01/05/2024', False), ('', False), (None, False),
    ])
    def test_parse_iso_date(self, value, ok):
        assert (parse_iso_date(value) is not None) is ok

    @pytest.mark.parametrize('value,ok', [
        ('2024', True), ('202405', True), ('20240501', True), ('20241301', False),
        ('2024-05-01', False), ('abc', False),
    ])
    def test_parse_fgdc_date(self, value, ok):
        assert (parse_fgdc_date(value) is not None) is ok

    @pytest.mark.parametrize('code,space,expected', [
        ('EPSG:4326', None, 4326),
        ('urn:ogc:def:crs:EPSG::3857', None, 3857),
        ('urn:ogc:def:crs:EPSG:6.6:4326', None, 4326),
        ('http://www.opengis.net/def/crs/EPSG/0/32633', None, 32633),
        ('4326', 'EPSG', 4326),
        ('4326', None, 4326),
        ('4326', 'ESRI', None),
        ('WGS 84', None, None),
        ('CRS84', None, 4326),
    ])
    def test_parse_epsg(self, code, space, expected):
        assert parse_epsg(code, space) == expected

    def test_bbox_problems(self):
        assert bbox_problems(0, 0, 10, 10) == []
        assert bbox_problems(170, -10, -170, 10) == []  # antimeridian crossing
        assert bbox_problems(10, 0, 5, 10)                # west > east, not a crossing
        assert bbox_problems(0, 10, 10, 0)                # south > north
        assert bbox_problems(-200, 0, 10, 10)
        assert bbox_problems(0, -91, 10, 10)
        assert bbox_problems(None, 0, 1, 1)
        assert bbox_problems(170, -10, -170, 10, allow_antimeridian=False)

    def test_is_placeholder(self):
        assert is_placeholder('TODO: abstract')
        assert is_placeholder('  todo')
        assert not is_placeholder('Todolist of roads')
        assert not is_placeholder(None)


# --------------------------------------------------------------------------- #
# ISO 19139
# --------------------------------------------------------------------------- #


class TestIso19139:
    def test_complete_record_passes(self, tmp_path):
        path = write_iso(tmp_path)
        assert detect_standard(path) == 'iso19139'
        report = check_metadata(path)
        assert report['standard'] == 'iso19139'
        assert report['kind'] == 'metadata'
        assert failing(report) == set(), report['checks']
        assert report['valid'] is True
        assert report['summary']['errors'] == 0

    def test_result_shape_matches_profiles(self, tmp_path):
        report = check_metadata(write_iso(tmp_path))
        for res in report['checks'].values():
            assert set(res) >= {'check_id', 'title', 'severity', 'status', 'message',
                                'violation_count', 'sample'}
            assert res['status'] in ('pass', 'fail', 'skip', 'error')

    def test_missing_mandatory_elements_are_errors(self, tmp_path):
        path = write_iso(tmp_path)
        text = path.read_text()
        start = text.index('<gmd:abstract>')
        end = text.index('</gmd:abstract>') + len('</gmd:abstract>')
        text = text[:start] + text[end:]
        text = text.replace('<gmd:title><gco:CharacterString>Roads</gco:CharacterString></gmd:title>',
                            '<gmd:title gco:nilReason="missing"/>')
        path.write_text(text)
        report = check_metadata(path)
        assert report['checks']['iso19115.abstract']['status'] == 'fail'
        assert report['checks']['iso19115.abstract']['severity'] == 'error'
        assert report['checks']['iso19115.title']['status'] == 'fail'
        assert report['valid'] is False

    def test_invalid_dates(self, tmp_path):
        report = check_metadata(write_iso(tmp_path, date='30/04/2024', stamp='2024-02-31'))
        assert report['checks']['iso19115.date']['status'] == 'fail'
        assert report['checks']['iso19115.metadata_date']['status'] == 'fail'
        assert report['valid'] is False

    def test_invalid_topic_category_and_email(self, tmp_path):
        report = check_metadata(write_iso(tmp_path, topic='roads', email='not-an-email'))
        assert report['checks']['iso19115.topic_category']['status'] == 'fail'
        assert report['checks']['iso19115.topic_category']['severity'] == 'warning'
        assert report['checks']['iso19115.contact_email']['status'] == 'fail'
        assert report['valid'] is True  # both are warnings

    @pytest.mark.parametrize('bbox', [
        dict(south=20, north=10),
        dict(west=-200),
        dict(north=95),
        dict(west=10, east=5),
        dict(east='abc'),
    ])
    def test_invalid_bbox(self, tmp_path, bbox):
        report = check_metadata(write_iso(tmp_path, **bbox))
        assert report['checks']['iso19115.bbox_valid']['status'] == 'fail'
        assert report['valid'] is False

    def test_antimeridian_bbox_is_valid(self, tmp_path):
        report = check_metadata(write_iso(tmp_path, west=170, east=-170))
        res = report['checks']['iso19115.bbox_valid']
        assert res['status'] == 'pass'
        assert 'antimeridian' in res['message']

    def test_missing_bbox_is_warning(self, tmp_path):
        path = write_iso(tmp_path)
        text = path.read_text()
        start = text.index('<gmd:extent>')
        end = text.index('</gmd:extent>') + len('</gmd:extent>')
        path.write_text(text[:start] + text[end:])
        report = check_metadata(path)
        assert report['checks']['iso19115.bbox']['status'] == 'fail'
        assert report['checks']['iso19115.bbox']['severity'] == 'warning'
        assert report['checks']['iso19115.bbox_valid']['status'] == 'skip'
        assert report['valid'] is True

    def test_file_identifier_and_language(self, tmp_path):
        report = check_metadata(write_iso(tmp_path, file_id='my-dataset-1', lang='English language'))
        assert report['checks']['iso19115.file_identifier']['status'] == 'fail'
        assert report['checks']['iso19115.language']['status'] == 'fail'
        report = check_metadata(write_iso(tmp_path, 'b.xml', file_id='{3F2504E0-4F89-11D3-9A0C-0305E82C3301}'))
        assert report['checks']['iso19115.file_identifier']['status'] == 'pass'

    def test_minimal_record_reports_every_missing_element(self, tmp_path):
        path = tmp_path / 'min.xml'
        path.write_text('<gmd:MD_Metadata xmlns:gmd="http://www.isotc211.org/2005/gmd"/>')
        report = check_metadata(path)
        assert report['standard'] == 'iso19139'
        assert {'iso19115.title', 'iso19115.abstract', 'iso19115.date', 'iso19115.metadata_date',
                'iso19115.contact', 'iso19115.keywords', 'iso19115.lineage'} <= failing(report)
        assert all(r['status'] != 'error' for r in report['checks'].values())

    def test_csw_wrapped_record(self, tmp_path):
        inner = write_iso(tmp_path).read_text().split('?>', 1)[1]
        path = tmp_path / 'csw.xml'
        path.write_text('<csw:GetRecordByIdResponse xmlns:csw="http://www.opengis.net/cat/csw/2.0.2">'
                        + inner + '</csw:GetRecordByIdResponse>')
        report = check_metadata(path)
        assert report['standard'] == 'iso19139'
        assert report['valid'] is True

    def test_iso19115_3(self, tmp_path):
        path = tmp_path / 'iso3.xml'
        path.write_text(ISO3_XML)
        assert detect_standard(path) == 'iso19115-3'
        report = check_metadata(path)
        assert report['standard'] == 'iso19115-3'
        assert failing(report) == set(), {k: v['message'] for k, v in report['checks'].items()
                                          if v['status'] != 'pass'}


class TestParseFailures:
    def test_malformed_xml(self, tmp_path):
        path = tmp_path / 'bad.xml'
        path.write_text('<gmd:MD_Metadata><unclosed>')
        report = check_metadata(path)
        assert report['valid'] is False
        assert report['checks']['metadata.parse']['status'] == 'fail'
        assert 'well-formed' in report['checks']['metadata.parse']['message']

    def test_unknown_root(self, tmp_path):
        path = tmp_path / 'other.xml'
        path.write_text('<foo><bar/></foo>')
        report = check_metadata(path)
        assert report['valid'] is False
        assert 'unrecognized' in report['checks']['metadata.parse']['message']

    def test_missing_file(self, tmp_path):
        report = check_metadata(tmp_path / 'nope.xml')
        assert report['valid'] is False

    def test_non_stac_json(self, tmp_path):
        path = tmp_path / 'x.json'
        path.write_text('{"hello": 1}')
        report = check_metadata(path)
        assert report['valid'] is False
        assert detect_standard(path) == 'unknown'


# --------------------------------------------------------------------------- #
# FGDC
# --------------------------------------------------------------------------- #


class TestFgdc:
    def test_complete_record_passes(self, tmp_path):
        path = write_fgdc(tmp_path)
        assert detect_standard(path) == 'fgdc'
        report = check_metadata(path)
        assert report['standard'] == 'fgdc'
        assert failing(report) == set(), report['checks']

    def test_single_date_time_period(self, tmp_path):
        report = check_metadata(write_fgdc(tmp_path, timeinfo='<sngdate><caldate>2021</caldate></sngdate>'))
        assert report['checks']['fgdc.time_period']['status'] == 'pass'

    def test_bad_dates(self, tmp_path):
        report = check_metadata(write_fgdc(
            tmp_path, pubdate='2024-01-15', metd='Unknown',
            timeinfo='<rngdates><begdate>20231231</begdate><enddate>20200101</enddate></rngdates>'))
        assert report['checks']['fgdc.pubdate']['status'] == 'fail'
        assert report['checks']['fgdc.metadata_date']['status'] == 'fail'
        assert 'after' in report['checks']['fgdc.time_period']['message']
        assert report['valid'] is False

    def test_unknown_pubdate_allowed(self, tmp_path):
        report = check_metadata(write_fgdc(tmp_path, pubdate='Unpublished material'))
        assert report['checks']['fgdc.pubdate']['status'] == 'pass'

    def test_invalid_progress(self, tmp_path):
        report = check_metadata(write_fgdc(tmp_path, progress='Done'))
        assert report['checks']['fgdc.status']['status'] == 'fail'

    def test_invalid_bounding(self, tmp_path):
        report = check_metadata(write_fgdc(tmp_path, north=30, south=40))
        assert report['checks']['fgdc.bbox']['status'] == 'fail'

    def test_missing_sections(self, tmp_path):
        path = tmp_path / 'f.xml'
        path.write_text('<metadata><idinfo><citation><citeinfo><title>X</title></citeinfo></citation>'
                        '</idinfo></metadata>')
        report = check_metadata(path)
        assert report['checks']['fgdc.title']['status'] == 'pass'
        assert {'fgdc.abstract', 'fgdc.purpose', 'fgdc.time_period', 'fgdc.status', 'fgdc.bbox',
                'fgdc.keywords', 'fgdc.access_constraints', 'fgdc.use_constraints',
                'fgdc.metadata_date', 'fgdc.metadata_contact'} <= failing(report)


# --------------------------------------------------------------------------- #
# Consistency against a dataset
# --------------------------------------------------------------------------- #


class TestConsistency:
    def test_consistent(self, tmp_path, points_gpkg):
        report = check_metadata(write_iso(tmp_path), dataset=points_gpkg)
        assert statuses(report)['consistency.bbox_extent'] == 'pass'
        assert statuses(report)['consistency.bbox_oversized'] == 'pass'
        assert statuses(report)['consistency.crs'] == 'pass'
        assert statuses(report)['consistency.feature_count'] == 'pass'
        assert report['valid'] is True

    def test_data_beyond_declared_bbox(self, tmp_path, points_gpkg):
        report = check_metadata(write_iso(tmp_path, east=5, north=5), dataset=points_gpkg)
        res = report['checks']['consistency.bbox_extent']
        assert res['status'] == 'fail'
        assert set(res['sample']) == {'east', 'north'}
        assert report['valid'] is False

    def test_tolerance_from_config(self, tmp_path, points_gpkg):
        cfg = Config(severities=dict(DEFAULT_SEVERITIES), thresholds={'metadata_bbox_tolerance_deg': 5})
        report = check_metadata(write_iso(tmp_path, east=5, north=5), dataset=points_gpkg, config=cfg)
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'

    def test_oversized_bbox(self, tmp_path, points_gpkg):
        report = check_metadata(write_iso(tmp_path, west=-180, east=180, south=-90, north=90),
                                dataset=points_gpkg)
        assert report['checks']['consistency.bbox_oversized']['status'] == 'fail'
        assert report['checks']['consistency.bbox_oversized']['severity'] == 'warning'
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'

    def test_crs_and_count_mismatch(self, tmp_path, points_gpkg):
        report = check_metadata(write_iso(tmp_path, epsg=3857, crs_code='EPSG:3857', count=10),
                                dataset=points_gpkg)
        assert report['checks']['consistency.crs']['status'] == 'fail'
        assert report['checks']['consistency.feature_count']['status'] == 'fail'
        assert report['checks']['consistency.feature_count']['violation_count'] == 7

    def test_projected_dataset_reprojected(self, tmp_path):
        gdf = gpd.GeoDataFrame({'v': [1]}, geometry=[box(10, 40, 11, 41)], crs='EPSG:4326').to_crs(32633)
        path = tmp_path / 'utm.gpkg'
        gdf.to_file(path)
        meta = write_iso(tmp_path, west=10, east=11, south=40, north=41, epsg=32633,
                         crs_code='urn:ogc:def:crs:EPSG::32633', count=1)
        report = check_metadata(meta, dataset=path)
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass', \
            report['checks']['consistency.bbox_extent']
        assert report['checks']['consistency.crs']['status'] == 'pass'

    def test_antimeridian(self, tmp_path):
        gdf = gpd.GeoDataFrame({'v': [1, 2]}, geometry=[Point(175, -15), Point(-175, -12)], crs=4326)
        meta = write_iso(tmp_path, west=170, east=-170, south=-20, north=-10, count=2)
        report = check_metadata(meta, gdf=gdf)
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'
        assert report['checks']['consistency.bbox_oversized']['status'] == 'pass'
        gdf2 = gpd.GeoDataFrame({'v': [1]}, geometry=[Point(-160, -15)], crs=4326)
        report = check_metadata(meta, gdf=gdf2)
        assert report['checks']['consistency.bbox_extent']['status'] == 'fail'

    def test_dataset_without_crs_skips(self, tmp_path):
        gdf = gpd.GeoDataFrame({'v': [1]}, geometry=[Point(1, 1)])
        report = check_metadata(write_iso(tmp_path), gdf=gdf)
        assert report['checks']['consistency.bbox_extent']['status'] == 'skip'
        assert report['checks']['consistency.crs']['status'] == 'skip'

    def test_empty_dataset_skips_bbox(self, tmp_path):
        gdf = gpd.GeoDataFrame({'v': []}, geometry=[], crs=4326)
        report = check_metadata(write_iso(tmp_path, count=0), gdf=gdf)
        assert report['checks']['consistency.bbox_extent']['status'] == 'skip'
        assert report['checks']['consistency.feature_count']['status'] == 'pass'

    def test_null_and_empty_geometries_ignored(self, tmp_path):
        gdf = gpd.GeoDataFrame({'v': [1, 2, 3]}, geometry=[Point(1, 1), None, Point()], crs=4326)
        assert data_bounds_wgs84(gdf) == (1.0, 1.0, 1.0, 1.0)
        report = check_metadata(write_iso(tmp_path, west=0, east=2, south=0, north=2), gdf=gdf)
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'

    def test_fgdc_consistency(self, tmp_path):
        gdf = gpd.GeoDataFrame({'v': [1, 2, 3]}, geometry=[Point(-95, 42)] * 3, crs=4326)
        report = check_metadata(write_fgdc(tmp_path), gdf=gdf)
        assert report['checks']['consistency.crs']['status'] == 'pass'
        assert report['checks']['consistency.feature_count']['status'] == 'pass'
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'
        planar = gdf.to_crs(5070)
        report = check_metadata(write_fgdc(tmp_path), gdf=planar)
        assert report['checks']['consistency.crs']['status'] == 'fail'

    def test_unloadable_dataset(self, tmp_path):
        bad = tmp_path / 'bad.gpkg'
        bad.write_text('nope')
        report = check_metadata(write_iso(tmp_path), dataset=bad)
        assert report['checks']['consistency.dataset']['status'] == 'fail'
        assert report['valid'] is False


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


def _non_placeholder_failures(report):
    return {cid: r['message'] for cid, r in report['checks'].items()
            if r['status'] in ('fail', 'error') and not r.get('placeholder')}


class TestGenerate:
    @pytest.mark.parametrize('standard', ['iso19139', 'fgdc'])
    def test_generated_passes_except_placeholders(self, tmp_path, standard):
        gdf = gpd.GeoDataFrame(
            {'id': [1, 2], 'name': ['a', 'b'], 'value': [1.5, 2.5]},
            geometry=[box(10, 40, 11, 41), box(12, 42, 13, 43)], crs='EPSG:4326').to_crs(32633)
        data = tmp_path / 'parcels.gpkg'
        gdf.to_file(data)
        xml = generate_metadata(data, standard=standard, title='Parcels', contact_email='a@b.org')
        ET.fromstring(xml.encode())  # well-formed
        out = tmp_path / f'{standard}.xml'
        out.write_text(xml)
        report = check_metadata(out, dataset=data)
        assert report['standard'] == standard
        assert _non_placeholder_failures(report) == {}
        assert report['valid'] is True
        placeholders = [r for r in report['checks'].values() if r.get('placeholder')]
        assert placeholders and all(r['severity'] == 'warning' for r in placeholders)
        assert report['checks']['consistency.crs']['status'] == 'pass'
        assert report['checks']['consistency.feature_count']['status'] == 'pass'
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'
        assert 'EPSG:32633' in xml
        assert 'value' in xml and 'name' in xml

    def test_iso_content(self, tmp_path, points_gpkg):
        xml = generate_metadata(points_gpkg, title='My points', abstract='Three points.')
        assert 'My points' in xml and 'Three points.' in xml
        assert 'point</gmd:MD_GeometricObjectTypeCode>' in xml
        assert '<gco:Integer>3</gco:Integer>' in xml
        assert 'GeoPackage' in xml
        report_path = tmp_path / 'm.xml'
        report_path.write_text(xml)
        report = check_metadata(report_path)
        assert report['checks']['iso19115.abstract']['status'] == 'pass'
        assert report['checks']['iso19115.contact_email'].get('placeholder') is True

    def test_fgdc_attribute_domains(self, points_gpkg):
        xml = generate_metadata(points_gpkg, standard='fgdc')
        root = ET.fromstring(xml.encode())
        labels = [a.findtext('attrlabl') for a in root.findall('eainfo/detailed/attr')]
        assert labels == ['id', 'name']
        rdom = root.find('eainfo/detailed/attr/attrdomv/rdom')
        assert rdom.findtext('rdommin') == '1.0' and rdom.findtext('rdommax') == '3.0'
        assert root.findtext('spdoinfo/ptvctinf/sdtsterm/sdtstype') == 'Entity point'

    @pytest.mark.parametrize('standard', ['iso19139', 'fgdc'])
    def test_no_crs_dataset_gets_placeholders(self, tmp_path, standard):
        gdf = gpd.GeoDataFrame({'v': [1]}, geometry=[LineString([(0, 0), (1, 1)])])
        xml = generate_metadata(gdf=gdf, standard=standard)
        out = tmp_path / 'm.xml'
        out.write_text(xml)
        report = check_metadata(out)
        assert _non_placeholder_failures(report) == {}
        bbox_id = 'iso19115.bbox_valid' if standard == 'iso19139' else 'fgdc.bbox'
        assert report['checks'][bbox_id].get('placeholder') is True

    def test_empty_and_mixed_dataset(self, tmp_path):
        empty = gpd.GeoDataFrame({'v': []}, geometry=[], crs=4326)
        out = tmp_path / 'e.xml'
        out.write_text(generate_metadata(gdf=empty))
        assert _non_placeholder_failures(check_metadata(out)) == {}
        mixed = gpd.GeoDataFrame({'v': [1, 2]}, geometry=[Point(0, 0), box(1, 1, 2, 2)], crs=4326)
        xml = generate_metadata(gdf=mixed)
        assert 'complex</gmd:MD_GeometricObjectTypeCode>' in xml

    def test_unknown_standard(self, points_gpkg):
        with pytest.raises(ValueError):
            generate_metadata(points_gpkg, standard='dcat')


# --------------------------------------------------------------------------- #
# Findings / severity integration
# --------------------------------------------------------------------------- #


class TestFindings:
    def test_findings_and_exit_code(self, tmp_path):
        report = check_metadata(write_iso(tmp_path, south=20, north=10, topic='roads'))
        findings = collect_findings({'metadata': report})
        ids = {f['check_id']: f['severity'] for f in findings}
        assert ids['metadata.iso19115.bbox_valid'] == 'error'
        assert ids['metadata.iso19115.topic_category'] == 'warning'
        assert exit_code(findings) == 1

    def test_warnings_only_exit_zero_unless_strict(self, tmp_path):
        report = check_metadata(write_iso(tmp_path, topic='roads'))
        findings = collect_findings({'metadata': report})
        assert findings and exit_code(findings) == 0
        assert exit_code(findings, strict=True) == 1

    def test_config_overrides(self, tmp_path):
        report = check_metadata(write_iso(tmp_path, south=20, north=10))
        sev = dict(DEFAULT_SEVERITIES)
        sev['metadata.iso19115.bbox_valid'] = 'off'
        assert 'metadata.iso19115.bbox_valid' not in {
            f['check_id'] for f in collect_findings({'metadata': report}, Config(severities=sev))}
        sev = dict(DEFAULT_SEVERITIES, metadata='off')
        assert collect_findings({'metadata': report}, Config(severities=sev)) == []

    def test_sarif(self, tmp_path):
        from geolint.core.sarif import to_sarif
        report = check_metadata(write_iso(tmp_path, south=20, north=10))
        sarif = to_sarif(collect_findings({'metadata': report}), str(report['file']))
        rules = {r['ruleId']: r['level'] for r in sarif['runs'][0]['results']}
        assert rules['metadata.iso19115.bbox_valid'] == 'error'
