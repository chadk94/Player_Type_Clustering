import assert from 'node:assert/strict';
import test from 'node:test';
import {priceMoveNeedsReview} from '../todays_plays.mjs';

test('price flags match five-cent send threshold including even money',()=>{
    for(const [before,after,review] of [[-110,-112,false],[-110,-114,false],[-110,-115,true],
        [-110,-105,true],[130,126,false],[130,125,true],[102,-102,false],[102,-103,true],
        [-100,100,false],[-120,-124,false],[-120,-125,true]]) {
        assert.equal(priceMoveNeedsReview(before,after),review,`${before} to ${after}`);
    }
});
