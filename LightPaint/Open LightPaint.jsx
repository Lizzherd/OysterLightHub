#target photoshop
// In Photoshop use File > Scripts > Browse and choose this file.
(function(){
  var command=new File(new File($.fileName).parent.fsName+'/Start.cmd');
  if(!command.exists||!command.execute())alert('Please open LightPaint/Start.cmd in the OysterLightLab folder.');
})();
