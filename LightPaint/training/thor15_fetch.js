'use strict';
// The remaining 12,210 training photos, never the official validation portion.
const {acquire}=require('./thor14_fetch');
const parts=[['remaining.bin',311902964,790461442,'8ec30ede7a354f9ee4a37b1fc592d06efa1dd9bd722399db45b3ec879bb95c3a']];
if(require.main===module)acquire(process.argv[2],parts).catch(err=>{console.error(err.message);process.exitCode=1;});
