import test from 'node:test'
import assert from 'node:assert/strict'
import { mapSnapshot } from '../src/mapSnapshot.js'

const now = Date.parse('2026-12-22T10:00:00Z')
const timestamp = new Date(now).toISOString()
const model = {
  timestamp, lats: [32.55, 32.815, 33.08], lons: [-97.05,-96.755,-96.46],
  pm25: [[1,2,3],[4,5,6],[7,8,9]],
}
const sensor = (lat,lon) => ({
  lat, lon, source:'purpleair', epa_corrected:1, name:'private', sensor_id:101, pm25:2,
})
const feed = {timestamp, sensors:[
  sensor(32.5501,-97.05), sensor(32.56,-96.46), sensor(33.08,-97.05),
  sensor(33.08,-96.46), {...sensor(32.815,-96.755),source:'openaq',epa_corrected:0},
]}

test('north is up and only nearby cells get estimates', () => {
  const map = mapSnapshot(feed, model, now)
  assert.deepEqual(map.grid,[70,-10,90,-10,50,-10,10,-10,30])
  assert.deepEqual(map.sensors[0],{lat:32.55,lon:-97.05,value:2,source:'PurpleAir'})
  assert.equal(map.sensors.at(-1).source,'OpenAQ')
  assert.equal(map.expires,now+600000)
})

test('invalid, raw and duplicate sites cannot enable estimates', () => {
  const a = feed.sensors[0]
  const map = mapSnapshot({timestamp,sensors:[
    ...feed.sensors.slice(0,4),a,{...a,pm25:-1},{...a,lon:-100},{...a,epa_corrected:0},
  ]},model,now)
  assert.equal(map.sparse,true)
  assert.equal(map.sensors.length,5)
  assert.throws(()=>mapSnapshot({timestamp,sensors:[]},model,now))
})

test('missing, expired or misaligned models keep readings only', () => {
  for (const m of [null, {...model,timestamp:new Date(now-3600000).toISOString()},
                   {...model,lats:[33.08,32.815,32.55]}, {...model,pm25:[]}]) {
    const map = mapSnapshot(feed,m,now)
    assert.equal(map.readingsOnly,true)
    assert.equal(map.sensors.length,5)
    assert.deepEqual(map.grid,[-10])
  }
  assert.throws(()=>mapSnapshot(feed,model,now+601000))
  assert.throws(()=>mapSnapshot({...feed,timestamp:'invalid'},model,now))
})
