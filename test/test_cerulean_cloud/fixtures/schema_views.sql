-- Synthetic rows for a disposable, migrated Cerulean database only.
-- Run inside a test transaction on the same connection as the queries. Roll back afterwards.

INSERT INTO trigger (id, trigger_logs, trigger_type) VALUES (-1,'test','test');
INSERT INTO sentinel1_grd (id,scene_id,start_time,end_time,url,geometry)
VALUES (-1,'comparison',now(),now(),'test','SRID=4326;POLYGON((5 5,6 5,6 6,5 6,5 5))');
INSERT INTO model (id,type,file_path,layers,cls_map,tile_width_m,tile_width_px,thresholds)
VALUES (-1,'test','test',ARRAY['VV'],'{}',100,256,'{}');
INSERT INTO orchestrator_run (id,inference_start_time,inference_end_time,inference_run_logs,geometry,trigger,model,sentinel1_grd)
SELECT -1,now(),now(),'test',geometry,-1,-1,-1 FROM sentinel1_grd WHERE id=-1;
INSERT INTO slick (id,slick_timestamp,geometry,active,orchestrator_run,inference_idx,cls)
SELECT k,now(),'SRID=4326;MULTIPOLYGON(((5 5,5.1 5,5.1 5.1,5 5.1,5 5)))',true,-1,1,
       (SELECT id FROM cls WHERE short_name='VESSEL')
FROM (VALUES (-11),(-12)) AS x(k);
INSERT INTO source (id,type,ext_id) VALUES (-21,1,'fixture-A'), (-22,1,'fixture-B');
INSERT INTO slick_to_source (slick,source,active,geojson_fc,geometry,hitl_verification,rank)
SELECT sk,src,true,'{}','SRID=4326;POINT(5 5)',true,1
FROM (VALUES (-11,-21),(-11,-22),(-12,-21)) AS a(sk,src);
